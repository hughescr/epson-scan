// PaddleOCR-VL engine kernels. GPL-3.0-or-later.
//
// Activations are bf16 in memory (stored as ushort bit patterns, converted by
// hand so no MSL bfloat support is assumed) and f32 inside kernels. Rounding
// to bf16 happens where MLX rounds, so results track the mlx-vlm reference.
// Weights live in one no-copy buffer over the mmapped safetensors file; every
// tensor in it starts at an address that is 2 mod 4, so weight reads use
// uchar/ushort loads only.

#include <metal_stdlib>
using namespace metal;

// Fixed-trip loops over fragment arrays must unroll fully, or the arrays are
// indexed dynamically and spill to memory (25x slower GEMM measured).
#define UNROLL _Pragma("clang loop unroll(full)")

static inline float bf(ushort b) { return as_type<float>(uint(b) << 16); }
static inline ushort tobf(float x) {
    uint u = as_type<uint>(x);
    if (isnan(x)) return ushort((u >> 16) | 0x40u);
    return ushort((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
static inline float rb(float x) { return bf(tobf(x)); }

// erf with ~1 ulp error. Polynomial from Norbert Juffa's faithfully rounded
// erff (https://stackoverflow.com/a/35148199), the same one MLX uses.
static inline float erf_f(float a) {
    float t = fabs(a), s = a * a, r, u;
    if (t > 0.927734375f) {
        r = fma(-1.72853470e-5f, t, 3.83197126e-4f);
        u = fma(-3.88396438e-3f, t, 2.42546219e-2f);
        r = fma(r, s, u);
        r = fma(r, t, -1.06777877e-1f);
        r = fma(r, t, -6.34846687e-1f);
        r = fma(r, t, -1.28717512e-1f);
        r = fma(r, t, -t);
        r = 1.0f - exp(r);
        r = copysign(r, a);
    } else {
        r = -5.96761703e-4f;
        r = fma(r, s, 4.99119423e-3f);
        r = fma(r, s, -2.67681349e-2f);
        r = fma(r, s, 1.12819925e-1f);
        r = fma(r, s, -3.76125336e-1f);
        r = fma(r, s, 1.28379166e-1f);
        r = fma(r, a, a);
    }
    return r;
}

static inline float gelu_tanh(float x) {
    float t = clamp(x, -10.0f, 10.0f);
    return 0.5f * x * (1.0f + precise::tanh(0.7978845608028654f * (t + 0.044715f * t * t * t)));
}
static inline float gelu_erf(float x) { return x * (1.0f + erf_f(x * 0.7071067811865476f)) * 0.5f; }
static inline float silu(float x) { return x / (1.0f + exp(-x)); }

// ---------------------------------------------------------------------------
// GEMM: Y[M,N] = epilogue(X[M,K] . W[N,K]^T)
// X bf16 row-major (row stride K), W either MLX 8-bit affine (bytes [N][K],
// scales/biases bf16 [N][K/64]) or dense bf16 [N][K]. 64x64 output tile per
// threadgroup of 4 simdgroups (2x2), each 32x32 = 4x4 8x8 fragments.
// Epilogue: optional round-before-bias, + bias, activation, + residual.
// ---------------------------------------------------------------------------
struct GemmArgs {
    uint M, N, K;
    uint w_off, s_off, b_off;   // byte offsets in the weight buffer
    uint bias_off;              // byte offset of bias (bf16 [N]) or 0xffffffff
    uint act;                   // 0 none, 1 gelu_tanh, 2 gelu_erf
    uint round_mm;              // round the matmul to bf16 before adding bias
    uint has_res;               // add residual R[M,N] after everything else
    uint x_stride, y_stride;    // row strides in elements
};

// Tiles live in threadgroup memory as bf16 bits (like MLX's steel GEMM:
// small tiles -> several threadgroups per core). Fragments are filled per
// lane: in an 8x8 simdgroup matrix, lane l holds row fm, columns fn, fn+1
// with qid = l/4, fm = (qid&4) + (l/2)%4, fn = (qid&2)*2 + (l%2)*2 (the
// layout MLX's steel/gemm/mma.h relies on).
constant constexpr uint BM = 64, BN = 64, BK = 32, LDS = BK + 8;

template <bool Q8>
static inline void gemm_impl(device const ushort *X, device const uchar *W, device ushort *Y,
                             device const ushort *R, constant GemmArgs &a,
                             threadgroup ushort *As, threadgroup ushort *Bs,
                             uint2 tg, ushort tid, ushort sg, ushort lane) {
    const uint m0 = tg.y * BM, n0 = tg.x * BN;
    const uint sr = (sg / 2) * 32, sc = (sg % 2) * 32;
    simdgroup_float8x8 acc[4][4];
    UNROLL for (int i = 0; i < 4; i++)
        UNROLL for (int j = 0; j < 4; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8>(0.f);
    const ushort qid = lane / 4;
    const ushort fm = (qid & 4) + ((lane / 2) % 4);
    const ushort fn = (qid & 2) * 2 + (lane % 2) * 2;

    // Loader mapping: thread -> (row, 16-wide k half).
    const uint lr = tid / 2, lk = (tid % 2) * 16;
    device const ushort *wb16 = (device const ushort *)(W + a.w_off);
    device const ushort *sc16 = (device const ushort *)(W + a.s_off);
    device const ushort *bi16 = (device const ushort *)(W + a.b_off);
    const uint groups = a.K / 64;
    const bool x_vec = (a.x_stride % 8) == 0;  // rows 16-byte aligned

    for (uint k0 = 0; k0 < a.K; k0 += BK) {
        // A tile
        {
            const uint row = m0 + lr;
            threadgroup ushort *dst = As + lr * LDS + lk;
            device const ushort *src = X + (ulong)row * a.x_stride + k0 + lk;
            if (row < a.M && x_vec && k0 + lk + 16 <= a.K) {
                *(threadgroup uint4 *)dst = *(device const uint4 *)src;
                *(threadgroup uint4 *)(dst + 8) = *(device const uint4 *)(src + 8);
            } else {
                for (uint i = 0; i < 16; i++) dst[i] = (row < a.M && k0 + lk + i < a.K) ? src[i] : ushort(0);
            }
        }
        // B tile (weights, row n, k chunk)
        {
            const uint n = n0 + lr;
            threadgroup ushort *dst = Bs + lr * LDS + lk;
            if (n < a.N) {
                if (Q8) {
                    const uint kk = k0 + lk;  // K is a multiple of 64 for quantised weights
                    const uint g = kk / 64;
                    const float s = bf(sc16[n * groups + g]);
                    const float b = bf(bi16[n * groups + g]);
                    device const ushort *src = (device const ushort *)(W + a.w_off + (ulong)n * a.K + kk);
                    for (uint i = 0; i < 8; i++) {
                        ushort two = src[i];
                        // MLX qmm dequantises into bf16 threadgroup tiles.
                        dst[2 * i] = tobf(s * float(two & 0xff) + b);
                        dst[2 * i + 1] = tobf(s * float(two >> 8) + b);
                    }
                } else {
                    device const ushort *src = wb16 + (ulong)n * a.K + k0 + lk;
                    if (k0 + lk + 16 <= a.K) {
                        for (uint i = 0; i < 16; i++) dst[i] = src[i];
                    } else {
                        for (uint i = 0; i < 16; i++) dst[i] = (k0 + lk + i < a.K) ? src[i] : ushort(0);
                    }
                }
            } else {
                for (uint i = 0; i < 16; i++) dst[i] = 0;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 af[4], bfm[4];
            UNROLL for (int i = 0; i < 4; i++) {
                threadgroup const ushort *p = As + (sr + 8 * i + fm) * LDS + kk + fn;
                thread auto &e = af[i].thread_elements();
                e[0] = bf(p[0]);
                e[1] = bf(p[1]);
            }
            UNROLL for (int j = 0; j < 4; j++) {
                // B[k][n] = W[n][k]: element (row fm = k, col fn = n).
                threadgroup const ushort *p = Bs + (sc + 8 * j + fn) * LDS + kk + fm;
                thread auto &e = bfm[j].thread_elements();
                e[0] = bf(p[0]);
                e[1] = bf(p[LDS]);
            }
            UNROLL for (int i = 0; i < 4; i++)
                UNROLL for (int j = 0; j < 4; j++) simdgroup_multiply_accumulate(acc[i][j], af[i], bfm[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Epilogue straight from fragments: lane holds (fm, fn) and (fm, fn+1).
    device const ushort *bias = (a.bias_off != 0xffffffffu) ? (device const ushort *)(W + a.bias_off) : nullptr;
    UNROLL for (int i = 0; i < 4; i++) {
        const uint row = m0 + sr + 8 * i + fm;
        UNROLL for (int j = 0; j < 4; j++) {
            thread auto &el = acc[i][j].thread_elements();
            UNROLL for (int e = 0; e < 2; e++) {
                const uint col = n0 + sc + 8 * j + fn + e;
                if (row >= a.M || col >= a.N) continue;
                float v = el[e];
                if (a.round_mm) v = rb(v);
                if (bias) v = rb(v + bf(bias[col]));
                else v = rb(v);
                if (a.act == 1) v = rb(gelu_tanh(v));
                else if (a.act == 2) v = rb(gelu_erf(v));
                if (a.has_res) v = rb(bf(R[(ulong)row * a.y_stride + col]) + v);
                Y[(ulong)row * a.y_stride + col] = tobf(v);
            }
        }
    }
}

kernel void gemm_q8(device const ushort *X [[buffer(0)]], device const uchar *W [[buffer(1)]],
                    device ushort *Y [[buffer(2)]], device const ushort *R [[buffer(3)]],
                    constant GemmArgs &a [[buffer(4)]],
                    uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup ushort As[BM * LDS];
    threadgroup ushort Bs[BN * LDS];
    gemm_impl<true>(X, W, Y, R, a, As, Bs, tg, tid, sg, lane);
}

kernel void gemm_bf16(device const ushort *X [[buffer(0)]], device const uchar *W [[buffer(1)]],
                      device ushort *Y [[buffer(2)]], device const ushort *R [[buffer(3)]],
                      constant GemmArgs &a [[buffer(4)]],
                      uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                      ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup ushort As[BM * LDS];
    threadgroup ushort Bs[BN * LDS];
    gemm_impl<false>(X, W, Y, R, a, As, Bs, tg, tid, sg, lane);
}

// ---------------------------------------------------------------------------
// LayerNorm over rows of D (bf16 in, bf16 out), one threadgroup per row.
// ---------------------------------------------------------------------------
struct NormArgs {
    uint D, w_off, b_off, in_stride, out_stride;
    float eps;
};

kernel void layernorm(device const ushort *X [[buffer(0)]], device const uchar *W [[buffer(1)]],
                      device ushort *Y [[buffer(2)]], constant NormArgs &a [[buffer(3)]],
                      uint row [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                      ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                      ushort nthreads [[threads_per_threadgroup]]) {
    threadgroup float red[32];
    device const ushort *x = X + (ulong)row * a.in_stride;
    const ushort nsg = (nthreads + 31) / 32;
    float s = 0.0f;
    for (uint i = tid; i < a.D; i += nthreads) s += bf(x[i]);
    s = simd_sum(s);
    if (lane == 0) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (ushort i = 0; i < nsg; i++) tot += red[i];
    const float mean = tot / float(a.D);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v = 0.0f;
    for (uint i = tid; i < a.D; i += nthreads) { float d = bf(x[i]) - mean; v += d * d; }
    v = simd_sum(v);
    if (lane == 0) red[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float vt = 0.0f;
    for (ushort i = 0; i < nsg; i++) vt += red[i];
    const float inv = rsqrt(vt / float(a.D) + a.eps);
    device const ushort *w = (device const ushort *)(W + a.w_off);
    device const ushort *b = (device const ushort *)(W + a.b_off);
    device ushort *y = Y + (ulong)row * a.out_stride;
    // MLX rounds the normalised value to bf16 before the affine part
    // (checked against mx.fast.layer_norm: 0 mismatches on 73k values).
    for (uint i = tid; i < a.D; i += nthreads) y[i] = tobf(rb((bf(x[i]) - mean) * inv) * bf(w[i]) + bf(b[i]));
}

// ---------------------------------------------------------------------------
// Vision 2D RoPE on q and k inside the fused qkv rows [T][3][16][72].
// rotary dims: first 36 = 18 freqs of the patch row, then 18 of the column;
// cos/sin tiled twice over 72; rotate_half pairs d with d+36.
// ---------------------------------------------------------------------------
struct RopeVisArgs { uint T; };

kernel void rope_vision(device ushort *QKV [[buffer(0)]], device const ushort2 *pos [[buffer(1)]],
                        constant float *inv_freq [[buffer(2)]], constant RopeVisArgs &a [[buffer(3)]],
                        uint2 gid [[thread_position_in_grid]]) {
    // gid.x: (which of q/k) * 16 * 36 + head * 36 + d (d < 36); gid.y: row
    const uint row = gid.y;
    if (row >= a.T || gid.x >= 2 * 16 * 36) return;
    const uint which = gid.x / (16 * 36);
    const uint head = (gid.x / 36) % 16;
    const uint d = gid.x % 36;
    const ushort2 p = pos[row];
    const float f = (d < 18) ? float(p.x) * inv_freq[d] : float(p.y) * inv_freq[d - 18];
    const float c = precise::cos(f), s = precise::sin(f);
    device ushort *v = QKV + (ulong)row * 3456 + which * 1152 + head * 72;
    const float x1 = bf(v[d]), x2 = bf(v[d + 36]);
    // out[d] = x[d] c - x[d+36] s ; out[d+36] = x[d+36] c + x[d] s
    v[d] = tobf(x1 * c + (-x2) * s);
    v[d + 36] = tobf(x2 * c + x1 * s);
}

// ---------------------------------------------------------------------------
// Segmented bidirectional flash attention for the vision tower.
// One threadgroup = 64 queries of one crop x one head; 8 simdgroups x 8 rows,
// so each K/V tile load serves 64 queries. K/V tiles are bf16 in threadgroup
// memory (vector-loaded); fragments are filled per lane (fm/fn layout as in
// the GEMM). Keys/values of the same crop only. head_dim 72 = 9 fragments.
// QKV rows [T][3][16][72] bf16, output [T][16][72] bf16.
// ---------------------------------------------------------------------------
struct AttnBlock { uint start, len, q0, pad; };
struct AttnArgs { float scale; };

constant constexpr uint HD = 72, AQ = 64, AK = 32, KLD = HD + 8, SLD = AK + 4;

kernel void attn_vision(device const ushort *QKV [[buffer(0)]], device ushort *O [[buffer(1)]],
                        device const AttnBlock *blocks [[buffer(2)]], constant AttnArgs &a [[buffer(3)]],
                        uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                        ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    // Declared as uint4 so the vector stores below are 16-byte aligned.
    threadgroup uint4 Ks4[AK * KLD / 8];
    threadgroup uint4 Vs4[AK * KLD / 8];
    threadgroup ushort *Ks = (threadgroup ushort *)Ks4;
    threadgroup ushort *Vs = (threadgroup ushort *)Vs4;
    threadgroup float Ss[8][8 * SLD];
    threadgroup float corr[8][8];
    const AttnBlock blk = blocks[tg.x];
    const uint head = tg.y;
    const uint qbase = blk.start + blk.q0;
    const uint nq = min(AQ, blk.len - blk.q0);
    const ushort qid = lane / 4;
    const ushort fm = (qid & 4) + ((lane / 2) % 4);
    const ushort fn = (qid & 2) * 2 + (lane % 2) * 2;

    // Q fragments straight from device memory: row fm = query, col fn = dim.
    simdgroup_float8x8 qf[9];
    {
        const uint r = sg * 8 + fm;
        device const ushort *q = QKV + (ulong)(qbase + r) * 3456 + head * HD;
        UNROLL for (int j = 0; j < 9; j++) {
            thread auto &e = qf[j].thread_elements();
            e[0] = (r < nq) ? bf(q[8 * j + fn]) : 0.0f;
            e[1] = (r < nq) ? bf(q[8 * j + fn + 1]) : 0.0f;
        }
    }
    simdgroup_float8x8 of[9];
    UNROLL for (int j = 0; j < 9; j++) of[j] = make_filled_simdgroup_matrix<float, 8>(0.f);

    // Per-row softmax state, held by the 4 lanes that own a row: row = lane/4.
    float m_run = -INFINITY, l_run = 0.0f;
    const uint my_row = lane / 4, my_c0 = (lane % 4) * 8;

    for (uint k0 = 0; k0 < blk.len; k0 += AK) {
        const uint nk = min(AK, blk.len - k0);
        // 32 rows x 9 uint4 for K and for V = 576 vector loads over 256 threads.
        for (uint i = tid; i < 2 * AK * 9; i += 256) {
            const uint which = i / (AK * 9), rem = i % (AK * 9);
            const uint r = rem / 9, c = rem % 9;
            threadgroup ushort *dst = (which ? Vs : Ks) + r * KLD + 8 * c;
            uint4 v = uint4(0);
            if (r < nk) v = *(device const uint4 *)(QKV + (ulong)(blk.start + k0 + r) * 3456 + (which + 1) * 1152 + head * HD + 8 * c);
            *(threadgroup uint4 *)dst = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // S = Q K^T (8 x 32); K^T fragment element (row fm = dim, col fn = key).
        UNROLL for (int c = 0; c < 4; c++) {
            simdgroup_float8x8 s = make_filled_simdgroup_matrix<float, 8>(0.f);
            UNROLL for (int j = 0; j < 9; j++) {
                simdgroup_float8x8 kf;
                thread auto &e = kf.thread_elements();
                e[0] = bf(Ks[(8 * c + fn) * KLD + 8 * j + fm]);
                e[1] = bf(Ks[(8 * c + fn + 1) * KLD + 8 * j + fm]);
                simdgroup_multiply_accumulate(s, qf[j], kf, s);
            }
            simdgroup_store(s, Ss[sg] + 8 * c, SLD);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        // Online softmax on my 8 columns of my row.
        threadgroup float *srow = Ss[sg] + my_row * SLD + my_c0;
        float mx = -INFINITY;
        UNROLL for (uint c = 0; c < 8; c++) {
            const float v = (k0 + my_c0 + c < blk.len) ? srow[c] * a.scale : -INFINITY;
            srow[c] = v;
            mx = max(mx, v);
        }
        mx = max(mx, simd_shuffle_xor(mx, 1));
        mx = max(mx, simd_shuffle_xor(mx, 2));
        const float m_new = max(m_run, mx);
        float sum = 0.0f;
        UNROLL for (uint c = 0; c < 8; c++) {
            const float p = exp(srow[c] - m_new);
            srow[c] = p;
            sum += p;
        }
        sum += simd_shuffle_xor(sum, 1);
        sum += simd_shuffle_xor(sum, 2);
        const float cf = exp(m_run - m_new);
        l_run = l_run * cf + sum;
        m_run = m_new;
        if (lane % 4 == 0) corr[sg][my_row] = cf;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        // Rescale O rows, then O += P V.
        {
            const float c = corr[sg][fm];
            UNROLL for (int j = 0; j < 9; j++) {
                thread auto &el = of[j].thread_elements();
                el[0] *= c;
                el[1] *= c;
            }
        }
        UNROLL for (int c = 0; c < 4; c++) {
            simdgroup_float8x8 pf;
            simdgroup_load(pf, Ss[sg] + 8 * c, SLD);
            UNROLL for (int j = 0; j < 9; j++) {
                // V fragment element (row fm = key, col fn = dim).
                simdgroup_float8x8 vf;
                thread auto &e = vf.thread_elements();
                e[0] = bf(Vs[(8 * c + fm) * KLD + 8 * j + fn]);
                e[1] = bf(Vs[(8 * c + fm) * KLD + 8 * j + fn + 1]);
                simdgroup_multiply_accumulate(of[j], pf, vf, of[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Normalise and store.
    if (lane % 4 == 0) corr[sg][my_row] = 1.0f / l_run;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint r = sg * 8 + fm;
    if (r < nq) {
        const float inv = corr[sg][fm];
        device ushort *o = O + (ulong)(qbase + r) * 1152 + head * HD;
        UNROLL for (int j = 0; j < 9; j++) {
            thread auto &el = of[j].thread_elements();
            o[8 * j + fn] = tobf(el[0] * inv);
            o[8 * j + fn + 1] = tobf(el[1] * inv);
        }
    }
}

// ---------------------------------------------------------------------------
// Add the bilinearly interpolated 27x27 position embedding (PyTorch
// align_corners=False semantics, source coordinate clamped at 0) to the patch
// embeddings, in place. table: dequantised f32 [27*27][1152].
// rowinfo[t] = (patch row, patch col, crop grid h, crop grid w).
// ---------------------------------------------------------------------------
struct PosArgs { uint T; uint G; };

static inline void bil_coord(uint i, uint n_out, uint n_in, thread uint &lo, thread uint &hi, thread float &lam) {
    const float scale = float(n_in) / float(n_out);
    float p = (float(i) + 0.5f) * scale - 0.5f;
    p = max(p, 0.0f);
    lo = min(uint(floor(p)), n_in - 1);
    hi = min(lo + 1, n_in - 1);
    lam = p - float(lo);
}

kernel void add_pos_embed(device ushort *E [[buffer(0)]], device const float *table [[buffer(1)]],
                          device const ushort4 *rowinfo [[buffer(2)]], constant PosArgs &a [[buffer(3)]],
                          uint2 gid [[thread_position_in_grid]]) {
    const uint row = gid.y, d = gid.x;
    if (row >= a.T || d >= 1152) return;
    const ushort4 ri = rowinfo[row];
    uint r0, r1, c0, c1;
    float rl, cl;
    bil_coord(ri.x, ri.z, a.G, r0, r1, rl);
    bil_coord(ri.y, ri.w, a.G, c0, c1, cl);
    const float tl = table[(r0 * a.G + c0) * 1152 + d], tr = table[(r0 * a.G + c1) * 1152 + d];
    const float bl = table[(r1 * a.G + c0) * 1152 + d], br = table[(r1 * a.G + c1) * 1152 + d];
    const float t = tl * (1.0f - cl) + tr * cl;
    const float b = bl * (1.0f - cl) + br * cl;
    const float pe = rb(t * (1.0f - rl) + b * rl);
    device ushort *e = E + (ulong)row * 1152 + d;
    *e = tobf(bf(*e) + pe);
}

// Gather 2x2 patch neighbourhoods into merged rows: dst[m] = concat of 4 src rows.
kernel void merge2x2(device const ushort *X [[buffer(0)]], device ushort *Y [[buffer(1)]],
                     device const uint *src [[buffer(2)]], constant uint &M [[buffer(3)]],
                     uint2 gid [[thread_position_in_grid]]) {
    const uint m = gid.y, d = gid.x;
    if (m >= M || d >= 4 * 1152) return;
    const uint which = d / 1152, dd = d % 1152;
    Y[(ulong)m * 4608 + d] = X[(ulong)src[m * 4 + which] * 1152 + dd];
}
