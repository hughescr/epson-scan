// PaddleOCR-VL text decoder kernels (ERNIE-4.5-0.3B-style). GPL-3.0-or-later.
// Appended to kernels.metal (shares bf/tobf/rb/UNROLL and the GEMM).
//
// Shapes: hidden 1024, 16 query heads x 128, 2 KV heads x 128 (GQA 8:1),
// MLP 3072, vocab 103424. KV cache: [slot][2 heads][128] bf16 per layer.

// Token embeddings, splicing image-token rows from the projector output.
struct EmbedArgs { uint T, w_off, s_off, b_off; };

kernel void embed_tokens(device const uint *ids [[buffer(0)]], device const int *img_row [[buffer(1)]],
                         device const ushort *V [[buffer(2)]], device const uchar *W [[buffer(3)]],
                         device ushort *Y [[buffer(4)]], constant EmbedArgs &a [[buffer(5)]],
                         uint2 gid [[thread_position_in_grid]]) {
    const uint t = gid.y, d = gid.x;
    if (t >= a.T || d >= 1024) return;
    const int r = img_row[t];
    if (r >= 0) {
        Y[(ulong)t * 1024 + d] = V[(ulong)r * 1024 + d];
        return;
    }
    const uint id = ids[t];
    // MLX dequantize: bf16(s * q + b), the product is exact in f32.
    const float s = bf(((device const ushort *)(W + a.s_off))[id * 16 + d / 64]);
    const float b = bf(((device const ushort *)(W + a.b_off))[id * 16 + d / 64]);
    const float q = float(W[a.w_off + (ulong)id * 1024 + d]);
    Y[(ulong)t * 1024 + d] = tobf(s * q + b);
}

// RMSNorm (MLX rounding: bf16(bf16(x * inv_rms) * w)). Optional row map
// gathers input rows (used to normalise only each sequence's last row).
struct RmsArgs { uint D, w_off, use_map; float eps; };

kernel void rmsnorm(device const ushort *X [[buffer(0)]], device const uchar *W [[buffer(1)]],
                    device ushort *Y [[buffer(2)]], constant RmsArgs &a [[buffer(3)]],
                    device const uint *map [[buffer(4)]],
                    uint row [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                    ushort nthreads [[threads_per_threadgroup]]) {
    threadgroup float red[32];
    const uint in_row = a.use_map ? map[row] : row;
    device const ushort *x = X + (ulong)in_row * a.D;
    const ushort nsg = (nthreads + 31) / 32;
    float s = 0.0f;
    for (uint i = tid; i < a.D; i += nthreads) { const float v = bf(x[i]); s += v * v; }
    s = simd_sum(s);
    if (lane == 0) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (ushort i = 0; i < nsg; i++) tot += red[i];
    const float inv = rsqrt(tot / float(a.D) + a.eps);
    device const ushort *w = (device const ushort *)(W + a.w_off);
    device ushort *y = Y + (ulong)row * a.D;
    for (uint i = tid; i < a.D; i += nthreads) y[i] = tobf(rb(bf(x[i]) * inv) * bf(w[i]));
}

// Multimodal RoPE (half-split pairs d, d+64; 64 frequencies, sections
// [16, 24, 24] use the t, h, w position). cos/sin are rounded to bf16 as in
// mlx-vlm. Rotates q in place, writes rotated k into the K cache and copies v
// into the V cache. Grid x: 18 x 64 rotation threads, then 256 copy threads.
kernel void rope_text(device ushort *Q [[buffer(0)]], device const ushort *K [[buffer(1)]],
                      device ushort *Kc [[buffer(2)]], device const uint4 *pos [[buffer(3)]],
                      device const uint *slot [[buffer(4)]], constant float *inv_freq [[buffer(5)]],
                      constant uint &T [[buffer(6)]], device const ushort *V [[buffer(7)]],
                      device ushort *Vc [[buffer(8)]], uint2 gid [[thread_position_in_grid]]) {
    const uint row = gid.y;
    if (row >= T || gid.x >= 18 * 64 + 256) return;
    if (gid.x >= 18 * 64) {
        const uint d = gid.x - 18 * 64;
        Vc[(ulong)slot[row] * 256 + d] = V[(ulong)row * 256 + d];
        return;
    }
    const uint head = gid.x / 64, j = gid.x % 64;
    const uint4 p = pos[row];
    const uint pp = (j < 16) ? p.x : ((j < 40) ? p.y : p.z);
    const float f = float(pp) * inv_freq[j];
    const float c = rb(precise::cos(f)), s = rb(precise::sin(f));
    float x, xp;
    if (head < 16) {
        device ushort *v = Q + (ulong)row * 2048 + head * 128;
        x = bf(v[j]);
        xp = bf(v[j + 64]);
        v[j] = tobf(x * c - xp * s);
        v[j + 64] = tobf(xp * c + x * s);
    } else {
        device const ushort *v = K + (ulong)row * 256 + (head - 16) * 128;
        device ushort *o = Kc + (ulong)slot[row] * 256 + (head - 16) * 128;
        x = bf(v[j]);
        xp = bf(v[j + 64]);
        o[j] = tobf(x * c - xp * s);
        o[j + 64] = tobf(xp * c + x * s);
    }
}

// Prefill attention: per sequence causal, GQA (query head h uses KV head h/8),
// K/V read from the cache. 32 queries x 1 head per threadgroup, 4 simdgroups.
struct TAttnBlock { uint q_row, len, q0, kv_base; };

constant constexpr uint TD = 128, TK = 32, TLD = TD + 8, TSLD = TK + 4;

kernel void attn_text_prefill(device const ushort *Q [[buffer(0)]], device const ushort *Kc [[buffer(1)]],
                              device const ushort *Vc [[buffer(2)]], device ushort *O [[buffer(3)]],
                              device const TAttnBlock *blocks [[buffer(4)]], constant float &scale [[buffer(5)]],
                              uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                              ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup ushort Ks[TK * TLD];
    threadgroup ushort Vs[TK * TLD];
    threadgroup float Ss[4][8 * TSLD];
    threadgroup float corr[4][8];
    const TAttnBlock blk = blocks[tg.x];
    const uint head = tg.y, kvh = head / 8;
    const uint nq = min(32u, blk.len - blk.q0);
    const ushort qid = lane / 4;
    const ushort fm = (qid & 4) + ((lane / 2) % 4);
    const ushort fn = (qid & 2) * 2 + (lane % 2) * 2;

    simdgroup_float8x8 qf[16], of[16];
    {
        const uint r = sg * 8 + fm;
        device const ushort *q = Q + (ulong)(blk.q_row + blk.q0 + r) * 2048 + head * TD;
        UNROLL for (int j = 0; j < 16; j++) {
            thread auto &e = qf[j].thread_elements();
            e[0] = (r < nq) ? bf(q[8 * j + fn]) : 0.0f;
            e[1] = (r < nq) ? bf(q[8 * j + fn + 1]) : 0.0f;
            of[j] = make_filled_simdgroup_matrix<float, 8>(0.f);
        }
    }
    float m_run = -INFINITY, l_run = 0.0f;
    const uint my_row = lane / 4, my_c0 = (lane % 4) * 8;
    const uint my_q = blk.q0 + sg * 8 + my_row;
    const uint kend = min(blk.len, blk.q0 + 32);

    for (uint k0 = 0; k0 < kend; k0 += TK) {
        {
            // 32 rows x 128 = 4096 values; thread -> row tid/4, 32-wide quarter.
            const uint r = tid / 4, c = (tid % 4) * 32;
            threadgroup ushort *kd = Ks + r * TLD + c;
            threadgroup ushort *vd = Vs + r * TLD + c;
            if (k0 + r < kend) {
                device const uint4 *ks = (device const uint4 *)(Kc + (ulong)(blk.kv_base + k0 + r) * 256 + kvh * TD + c);
                device const uint4 *vs = (device const uint4 *)(Vc + (ulong)(blk.kv_base + k0 + r) * 256 + kvh * TD + c);
                UNROLL for (int i = 0; i < 4; i++) {
                    ((threadgroup uint4 *)kd)[i] = ks[i];
                    ((threadgroup uint4 *)vd)[i] = vs[i];
                }
            } else {
                UNROLL for (int i = 0; i < 4; i++) {
                    ((threadgroup uint4 *)kd)[i] = uint4(0);
                    ((threadgroup uint4 *)vd)[i] = uint4(0);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL for (int c = 0; c < 4; c++) {
            simdgroup_float8x8 s = make_filled_simdgroup_matrix<float, 8>(0.f);
            UNROLL for (int j = 0; j < 16; j++) {
                // K^T fragment: element (row fm = dim, col fn = key).
                simdgroup_float8x8 kf;
                thread auto &e = kf.thread_elements();
                e[0] = bf(Ks[(8 * c + fn) * TLD + 8 * j + fm]);
                e[1] = bf(Ks[(8 * c + fn + 1) * TLD + 8 * j + fm]);
                simdgroup_multiply_accumulate(s, qf[j], kf, s);
            }
            simdgroup_store(s, Ss[sg] + 8 * c, TSLD);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float *srow = Ss[sg] + my_row * TSLD + my_c0;
        float mx = -INFINITY;
        UNROLL for (uint c = 0; c < 8; c++) {
            const uint key = k0 + my_c0 + c;
            const float v = (key < kend && key <= my_q) ? srow[c] * scale : -INFINITY;
            srow[c] = v;
            mx = max(mx, v);
        }
        mx = max(mx, simd_shuffle_xor(mx, 1));
        mx = max(mx, simd_shuffle_xor(mx, 2));
        const float m_new = max(m_run, mx);
        float sum = 0.0f;
        UNROLL for (uint c = 0; c < 8; c++) {
            const float p = (srow[c] == -INFINITY) ? 0.0f : exp(srow[c] - m_new);
            srow[c] = p;
            sum += p;
        }
        sum += simd_shuffle_xor(sum, 1);
        sum += simd_shuffle_xor(sum, 2);
        const float cf = (m_run == -INFINITY) ? 0.0f : exp(m_run - m_new);
        l_run = l_run * cf + sum;
        m_run = m_new;
        if (lane % 4 == 0) corr[sg][my_row] = cf;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        {
            const float cc = corr[sg][fm];
            UNROLL for (int j = 0; j < 16; j++) {
                thread auto &el = of[j].thread_elements();
                el[0] *= cc;
                el[1] *= cc;
            }
        }
        UNROLL for (int c = 0; c < 4; c++) {
            simdgroup_float8x8 pf;
            simdgroup_load(pf, Ss[sg] + 8 * c, TSLD);
            UNROLL for (int j = 0; j < 16; j++) {
                simdgroup_float8x8 vf;
                thread auto &e = vf.thread_elements();
                e[0] = bf(Vs[(8 * c + fm) * TLD + 8 * j + fn]);
                e[1] = bf(Vs[(8 * c + fm) * TLD + 8 * j + fn + 1]);
                simdgroup_multiply_accumulate(of[j], pf, vf, of[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane % 4 == 0) corr[sg][my_row] = 1.0f / l_run;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint r = sg * 8 + fm;
    if (r < nq) {
        const float inv = corr[sg][fm];
        device ushort *o = O + (ulong)(blk.q_row + blk.q0 + r) * 2048 + head * TD;
        UNROLL for (int j = 0; j < 16; j++) {
            thread auto &el = of[j].thread_elements();
            o[8 * j + fn] = tobf(el[0] * inv);
            o[8 * j + fn + 1] = tobf(el[1] * inv);
        }
    }
}

// Decode attention, split over keys (flash-decoding): one new query per
// sequence. Pass 1: threadgroup = (64-key chunk, row * 2 + KV head); 256
// threads score the chunk for the 8 query heads of that KV head and write an
// unnormalised partial output with its max and sum. Pass 2 merges chunks.
struct DecRow { uint kv_base, len, pad0, pad1; };

constant constexpr uint DCH = 64;

kernel void attn_decode_part(device const ushort *Q [[buffer(0)]], device const ushort *Kc [[buffer(1)]],
                             device const ushort *Vc [[buffer(2)]], device float *Po [[buffer(3)]],
                             device float *Pml [[buffer(4)]], device const DecRow *rows [[buffer(5)]],
                             constant float &scale [[buffer(6)]], constant uint &nch [[buffer(7)]],
                             uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                             ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float qs[8][128];
    threadgroup float sc[8][DCH];
    const uint chunk = tg.x, row = tg.y / 2, kvh = tg.y % 2;
    const DecRow r = rows[row];
    const uint c0 = chunk * DCH;
    if (c0 >= r.len) return;
    const uint n = min(DCH, r.len - c0);
    for (uint i = tid; i < 1024; i += 256) qs[i / 128][i % 128] = bf(Q[(ulong)row * 2048 + kvh * 1024 + i]) * scale;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        // Scores: thread -> key tid % 64, heads 2 * (tid / 64) and +1.
        const uint key = tid % DCH, h0 = 2 * (tid / DCH);
        float a0 = 0.0f, a1 = 0.0f;
        if (key < n) {
            device const uint4 *k = (device const uint4 *)(Kc + (ulong)(r.kv_base + c0 + key) * 256 + kvh * 128);
            UNROLL for (int i = 0; i < 16; i++) {
                const uint4 w = k[i];
                const uint ws[4] = {w.x, w.y, w.z, w.w};
                UNROLL for (int e = 0; e < 4; e++) {
                    const float lo = as_type<float>(ws[e] << 16), hi = as_type<float>(ws[e] & 0xffff0000u);
                    const uint d = 8 * i + 2 * e;
                    a0 += qs[h0][d] * lo + qs[h0][d + 1] * hi;
                    a1 += qs[h0 + 1][d] * lo + qs[h0 + 1][d + 1] * hi;
                }
            }
        }
        sc[h0][key] = (key < n) ? a0 : -INFINITY;
        sc[h0 + 1][key] = (key < n) ? a1 : -INFINITY;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        // Softmax pieces: simdgroup sg owns head sg (2 keys per lane).
        const uint h = sg;
        const float s0 = sc[h][lane], s1 = sc[h][lane + 32];
        const float m = simd_max(max(s0, s1));
        const float p0 = (s0 == -INFINITY) ? 0.0f : exp(s0 - m);
        const float p1 = (s1 == -INFINITY) ? 0.0f : exp(s1 - m);
        sc[h][lane] = p0;
        sc[h][lane + 32] = p1;
        const float l = simd_sum(p0 + p1);
        if (lane == 0) {
            device float *ml = Pml + (((ulong)row * 2 + kvh) * nch + chunk) * 16 + h * 2;
            ml[0] = m;
            ml[1] = l;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint oh = tid / 32, od = (tid % 32) * 4;
    float o[4] = {0, 0, 0, 0};
    for (uint j = 0; j < n; j++) {
        const float p = sc[oh][j];
        const uint2 v = *(device const uint2 *)(Vc + (ulong)(r.kv_base + c0 + j) * 256 + kvh * 128 + od);
        o[0] += p * as_type<float>(v.x << 16);
        o[1] += p * as_type<float>(v.x & 0xffff0000u);
        o[2] += p * as_type<float>(v.y << 16);
        o[3] += p * as_type<float>(v.y & 0xffff0000u);
    }
    device float4 *po = (device float4 *)(Po + ((((ulong)row * 2 + kvh) * nch + chunk) * 8 + oh) * 128 + od);
    *po = float4(o[0], o[1], o[2], o[3]);
}

// Pass 2: grid (16 heads, rows), 128 threads = head dims.
kernel void attn_decode_merge(device const float *Po [[buffer(0)]], device const float *Pml [[buffer(1)]],
                              device ushort *O [[buffer(2)]], device const DecRow *rows [[buffer(3)]],
                              constant uint &nch [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                              ushort d [[thread_index_in_threadgroup]]) {
    const uint head = tg.x, row = tg.y, kvh = head / 8, h = head % 8;
    const uint used = (rows[row].len + DCH - 1) / DCH;
    const ulong base = ((ulong)row * 2 + kvh) * nch;
    float m = -INFINITY;
    for (uint c = 0; c < used; c++) m = max(m, Pml[(base + c) * 16 + h * 2]);
    float l = 0.0f, o = 0.0f;
    for (uint c = 0; c < used; c++) {
        const float f = exp(Pml[(base + c) * 16 + h * 2] - m);
        l += Pml[(base + c) * 16 + h * 2 + 1] * f;
        o += Po[((base + c) * 8 + h) * 128 + d] * f;
    }
    O[(ulong)row * 2048 + head * 128 + d] = tobf(o / l);
}

// MLX swiglu = silu(g) * u with every bf16 op rounded (checked: 0 mismatches
// on 200k values): e = bf(exp|g|), y = bf(1 / bf(1 + e)),
// sig = g < 0 ? y : bf(1 - y), out = bf(bf(g * sig) * u). g, u: bf16 values.
static inline float swiglu_mlx(float g, float u) {
    const float e = rb(precise::exp(fabs(g)));
    const float y = rb(1.0f / rb(1.0f + e));
    const float sig = (g < 0.0f) ? y : rb(1.0f - y);
    return rb(rb(g * sig) * u);
}

kernel void swiglu(device const ushort *G [[buffer(0)]], device const ushort *U [[buffer(1)]],
                   device ushort *Y [[buffer(2)]], constant uint &n [[buffer(3)]],
                   uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    Y[i] = tobf(swiglu_mlx(bf(G[i]), bf(U[i])));
}

// Batched quantised matrix-vector product with MLX qmv numerics
// (per 64-group: scale * sum(x * q) + bias * sum(x), no weight rounding):
// y = bf16(x . W^T) (+ residual, rounded again).
// One simdgroup per output row, MR input rows at once; each weight byte is
// read once per dispatch. The lane partition and summation order follow MLX's
// qmv_fast for 8 bits (lane handles 8 consecutive values of each 256-wide
// block; sum(x) and sum(x*q) accumulate sequentially; s*dot + b*sum per
// block; one simd_sum at the end), so results track MLX's decode closely.
struct QmvArgs { uint M, N, K, w_off, s_off, b_off, has_res, x_stride, y_stride; };

template <int MR>
static inline void qmv_impl(device const ushort *X, device const uchar *W, device ushort *Y, device const ushort *R,
                            constant QmvArgs &a, uint tgx, ushort sg, ushort lane) {
    const uint n = tgx * 8 + sg;
    if (n >= a.N) return;
    const uint groups = a.K / 64;
    device const ushort *sc = (device const ushort *)(W + a.s_off) + n * groups;
    device const ushort *bi = (device const ushort *)(W + a.b_off) + n * groups;
    device const ushort *wr = (device const ushort *)(W + a.w_off + (ulong)n * a.K);
    float acc[MR];
    UNROLL for (int m = 0; m < MR; m++) acc[m] = 0.0f;
    for (uint k = lane * 8; k < a.K; k += 256) {
        const uint g = k / 64;
        const float s = bf(sc[g]), b = bf(bi[g]);
        float q[8];
        UNROLL for (int i = 0; i < 4; i++) {
            const ushort two = wr[k / 2 + i];
            q[2 * i] = float(two & 0xff);
            q[2 * i + 1] = float(two >> 8);
        }
        UNROLL for (int m = 0; m < MR; m++) {
            if (uint(m) < a.M) {
                const uint4 xv = *(device const uint4 *)(X + (ulong)m * a.x_stride + k);
                const uint xs[4] = {xv.x, xv.y, xv.z, xv.w};
                float xf[8];
                UNROLL for (int i = 0; i < 4; i++) {
                    xf[2 * i] = as_type<float>(xs[i] << 16);
                    xf[2 * i + 1] = as_type<float>(xs[i] & 0xffff0000u);
                }
                float sx = 0.0f, dot = 0.0f;
                UNROLL for (int i = 0; i < 8; i++) sx += xf[i];
                UNROLL for (int i = 0; i < 8; i++) dot += xf[i] * q[i];
                acc[m] += s * dot + sx * b;
            }
        }
    }
    UNROLL for (int m = 0; m < MR; m++) {
        const float v = simd_sum(acc[m]);
        if (lane == 0 && uint(m) < a.M) {
            float y = rb(v);
            if (a.has_res) y = rb(bf(R[(ulong)m * a.y_stride + n]) + y);
            Y[(ulong)m * a.y_stride + n] = tobf(y);
        }
    }
}

#define QMV(MR)                                                                                          \
    kernel void qmv##MR##_1(device const ushort *X [[buffer(0)]], device const uchar *W [[buffer(1)]],   \
                            device ushort *Y [[buffer(2)]], device const ushort *R [[buffer(3)]],        \
                            constant QmvArgs &a [[buffer(4)]], uint tgx [[threadgroup_position_in_grid]], \
                            ushort sg [[simdgroup_index_in_threadgroup]],                                \
                            ushort lane [[thread_index_in_simdgroup]]) {                                 \
        qmv_impl<MR>(X, W, Y, R, a, tgx, sg, lane);                                                      \
    }
QMV(1)
QMV(2)
QMV(4)
QMV(8)
QMV(16)
QMV(32)

// Batched GEMV for many decode rows with the same per-element arithmetic as
// qmv_impl (lane partition, sequential dot/sum, s*dot + b*sum per block, one
// simd_sum), so every output is bit-identical to qmv_impl's. Each simdgroup
// computes R adjacent outputs for MB input rows: one x load serves R outputs
// and one weight load serves MB rows. Grid: (N / (8 R), ceil(M / MB)).
template <int R, int MB>
static inline void qmvb_impl(device const ushort *X, device const uchar *W, device ushort *Y, device const ushort *Res,
                             constant QmvArgs &a, uint2 tg, ushort sg, ushort lane) {
    const uint n0 = (tg.x * 8 + sg) * R;
    const uint m0 = tg.y * MB;
    if (n0 >= a.N) return;
    const uint groups = a.K / 64;
    float acc[MB][R];
    UNROLL for (int m = 0; m < MB; m++) UNROLL for (int r = 0; r < R; r++) acc[m][r] = 0.0f;
    for (uint k = lane * 8; k < a.K; k += 256) {
        const uint g = k / 64;
        float s[R], b[R], q[R][8];
        UNROLL for (int r = 0; r < R; r++) {
            s[r] = bf(((device const ushort *)(W + a.s_off))[(n0 + r) * groups + g]);
            b[r] = bf(((device const ushort *)(W + a.b_off))[(n0 + r) * groups + g]);
            device const ushort *wr = (device const ushort *)(W + a.w_off + (ulong)(n0 + r) * a.K);
            UNROLL for (int i = 0; i < 4; i++) {
                const ushort two = wr[k / 2 + i];
                q[r][2 * i] = float(two & 0xff);
                q[r][2 * i + 1] = float(two >> 8);
            }
        }
        UNROLL for (int m = 0; m < MB; m++) {
            if (m0 + uint(m) < a.M) {
                const uint4 xv = *(device const uint4 *)(X + (ulong)(m0 + m) * a.x_stride + k);
                const uint xs[4] = {xv.x, xv.y, xv.z, xv.w};
                float xf[8];
                UNROLL for (int i = 0; i < 4; i++) {
                    xf[2 * i] = as_type<float>(xs[i] << 16);
                    xf[2 * i + 1] = as_type<float>(xs[i] & 0xffff0000u);
                }
                float sx = 0.0f;
                UNROLL for (int i = 0; i < 8; i++) sx += xf[i];
                UNROLL for (int r = 0; r < R; r++) {
                    float dot = 0.0f;
                    UNROLL for (int i = 0; i < 8; i++) dot += xf[i] * q[r][i];
                    acc[m][r] += s[r] * dot + sx * b[r];
                }
            }
        }
    }
    UNROLL for (int m = 0; m < MB; m++) {
        UNROLL for (int r = 0; r < R; r++) {
            const float v = simd_sum(acc[m][r]);
            const uint row = m0 + m, n = n0 + r;
            if (lane == 0 && row < a.M) {
                float y = rb(v);
                if (a.has_res) y = rb(bf(Res[(ulong)row * a.y_stride + n]) + y);
                Y[(ulong)row * a.y_stride + n] = tobf(y);
            }
        }
    }
}

#define QMVB(R, MB)                                                                                         \
    kernel void qmvb##R##_##MB(device const ushort *X [[buffer(0)]], device const uchar *W [[buffer(1)]],   \
                               device ushort *Y [[buffer(2)]], device const ushort *Res [[buffer(3)]],      \
                               constant QmvArgs &a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]], \
                               ushort sg [[simdgroup_index_in_threadgroup]],                                \
                               ushort lane [[thread_index_in_simdgroup]]) {                                 \
        qmvb_impl<R, MB>(X, W, Y, Res, a, tg, sg, lane);                                                    \
    }
QMVB(1, 8)
QMVB(2, 8)
QMVB(4, 8)
QMVB(4, 4)
QMVB(2, 16)

// The argmax kernels below (head_argmax*, argmax_partials, argmax_rows) are
// adapted from erisinky (https://github.com/Eriskii/erisinky,
// GPL-3.0-or-later).
//
// lm_head fused with argmax: the qmvb arithmetic (so logits are bit-identical
// to the unfused path), but instead of storing logits each threadgroup keeps,
// per input row, the best bf16 logit of its 32 vocabulary rows (first index on
// ties) and writes (value, index) to P[row][tg.x]. argmax_partials finishes.
template <int MB>
static inline void head_argmax_impl(device const ushort *X, device const uchar *W, device float2 *P, constant QmvArgs &a,
                                    uint2 tg, ushort sg, ushort lane, uint ntg, threadgroup float (*bv)[MB],
                                    threadgroup uint (*bi)[MB]) {
    constexpr int R = 4;
    const uint n0 = (tg.x * 8 + sg) * R;
    const uint m0 = tg.y * MB;
    const uint groups = a.K / 64;
    float acc[MB][R];
    UNROLL for (int m = 0; m < MB; m++) UNROLL for (int r = 0; r < R; r++) acc[m][r] = 0.0f;
    for (uint k = lane * 8; k < a.K; k += 256) {
        const uint g = k / 64;
        float s[R], b[R], q[R][8];
        UNROLL for (int r = 0; r < R; r++) {
            s[r] = bf(((device const ushort *)(W + a.s_off))[(n0 + r) * groups + g]);
            b[r] = bf(((device const ushort *)(W + a.b_off))[(n0 + r) * groups + g]);
            device const ushort *wr = (device const ushort *)(W + a.w_off + (ulong)(n0 + r) * a.K);
            UNROLL for (int i = 0; i < 4; i++) {
                const ushort two = wr[k / 2 + i];
                q[r][2 * i] = float(two & 0xff);
                q[r][2 * i + 1] = float(two >> 8);
            }
        }
        UNROLL for (int m = 0; m < MB; m++) {
            if (m0 + uint(m) < a.M) {
                const uint4 xv = *(device const uint4 *)(X + (ulong)(m0 + m) * a.x_stride + k);
                const uint xs[4] = {xv.x, xv.y, xv.z, xv.w};
                float xf[8];
                UNROLL for (int i = 0; i < 4; i++) {
                    xf[2 * i] = as_type<float>(xs[i] << 16);
                    xf[2 * i + 1] = as_type<float>(xs[i] & 0xffff0000u);
                }
                float sx = 0.0f;
                UNROLL for (int i = 0; i < 8; i++) sx += xf[i];
                UNROLL for (int r = 0; r < R; r++) {
                    float dot = 0.0f;
                    UNROLL for (int i = 0; i < 8; i++) dot += xf[i] * q[r][i];
                    acc[m][r] += s[r] * dot + sx * b[r];
                }
            }
        }
    }
    UNROLL for (int m = 0; m < MB; m++) {
        float best = -INFINITY;
        uint idx = n0;
        UNROLL for (int r = 0; r < R; r++) {
            const float v = rb(simd_sum(acc[m][r]));
            if (v > best) { best = v; idx = n0 + r; }
        }
        if (lane == 0) { bv[sg][m] = best; bi[sg][m] = idx; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < MB && m0 + lane < a.M) {
        float best = bv[0][lane];
        uint idx = bi[0][lane];
        for (int s2 = 1; s2 < 8; s2++) {
            if (bv[s2][lane] > best) { best = bv[s2][lane]; idx = bi[s2][lane]; }
        }
        P[(ulong)(m0 + lane) * ntg + tg.x] = float2(best, as_type<float>(idx));
    }
}

kernel void head_argmax4(device const ushort *X [[buffer(0)]], device const uchar *W [[buffer(1)]],
                         device float2 *P [[buffer(2)]], constant QmvArgs &a [[buffer(3)]],
                         uint2 tg [[threadgroup_position_in_grid]], uint2 ntg [[threadgroups_per_grid]],
                         ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float bv[8][4];
    threadgroup uint bi[8][4];
    head_argmax_impl<4>(X, W, P, a, tg, sg, lane, ntg.x, bv, bi);
}
kernel void head_argmax1(device const ushort *X [[buffer(0)]], device const uchar *W [[buffer(1)]],
                         device float2 *P [[buffer(2)]], constant QmvArgs &a [[buffer(3)]],
                         uint2 tg [[threadgroup_position_in_grid]], uint2 ntg [[threadgroups_per_grid]],
                         ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float bv[8][1];
    threadgroup uint bi[8][1];
    head_argmax_impl<1>(X, W, P, a, tg, sg, lane, ntg.x, bv, bi);
}

// Per row: the first index of the maximum over the threadgroup partials.
kernel void argmax_partials(device const float2 *P [[buffer(0)]], device uint *out [[buffer(1)]],
                            constant uint &n [[buffer(2)]], uint row [[threadgroup_position_in_grid]],
                            ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float bv[32];
    threadgroup uint bi[32];
    device const float2 *p = P + (ulong)row * n;
    float best = -INFINITY;
    uint idx = 0xffffffffu;
    for (uint i = tid; i < n; i += 1024) {
        const float2 e = p[i];
        if (e.x > best) { best = e.x; idx = as_type<uint>(e.y); }
    }
    const float m = simd_max(best);
    uint c = simd_min(best == m ? idx : 0xffffffffu);
    if (lane == 0) { bv[sg] = m; bi[sg] = c; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const float v = bv[lane];
        const float m2 = simd_max(v);
        const uint c2 = simd_min(v == m2 ? bi[lane] : 0xffffffffu);
        if (lane == 0) out[row] = c2;
    }
}

// Copy n 16-byte words (KV cache relocation).
kernel void copy16(device const uint4 *src [[buffer(0)]], device uint4 *dst [[buffer(1)]], constant uint &n [[buffer(2)]],
                   uint i [[thread_position_in_grid]]) {
    if (i < n) dst[i] = src[i];
}

// Row argmax over bf16 logits, first index on ties (like mx.argmax).
kernel void argmax_rows(device const ushort *L [[buffer(0)]], device uint *out [[buffer(1)]],
                        constant uint &V [[buffer(2)]], uint row [[threadgroup_position_in_grid]],
                        ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float bv[32];
    threadgroup uint bi[32];
    device const ushort *l = L + (ulong)row * V;
    float best = -INFINITY;
    uint idx = 0xffffffffu;
    for (uint i = tid; i < V; i += 1024) {
        const float v = bf(l[i]);
        if (v > best) { best = v; idx = i; }
    }
    const float m = simd_max(best);
    uint c = simd_min(best == m ? idx : 0xffffffffu);
    if (lane == 0) { bv[sg] = m; bi[sg] = c; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const float v = bv[lane];
        const float m2 = simd_max(v);
        const uint c2 = simd_min(v == m2 ? bi[lane] : 0xffffffffu);
        if (lane == 0) out[row] = c2;
    }
}
