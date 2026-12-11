// OvisOCR2 text decoder kernels: Qwen3.5 hybrid stack (18 Gated DeltaNet
// layers + 6 gated full-attention layers), MLX 8-bit affine weights (group 64).
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Compiled in one library after vision.metal (uses bf(), tg_sum(),
// frag_coord() and UNROLL from there). Activations are f32; prefill matrix
// products stage int8 weights dequantised to f16 in threadgroup memory with
// f32 accumulation; decode matrix-vector products dequantise to f32.
//
// Batch invariance: every kernel computes each output element of a row with
// an arithmetic order that depends only on that row's own data and length,
// never on how many rows share the dispatch. That is what makes a page's
// text independent of the batch it is decoded in.
//
// The Gated DeltaNet recurrence is ported from mlx-vlm's packed Dk=128
// kernel (mlx_vlm/models/qwen3_5/gated_delta.py, MIT licence; mlx-vlm
// vendors it from mlx-lm, also MIT): eight value rows per simdgroup, four
// lanes per row, 32 state elements per lane, the same partial-sum tree.

inline float silu(float x) { return x / (1.0f + exp(-x)); }
inline float sigm(float x) { return 1.0f / (1.0f + exp(-x)); }

constant constexpr uint QKV_W = 6144;  // DeltaNet q (2048) | k (2048) | v (2048)
constant constexpr uint GDN_STATE = 16 * 128 * 128;  // floats per DeltaNet layer per slot

// ---------------------------------------------------------------------------
// Prefill GEMM with int8 weights:
//   C[M,N] = epi(A[M,K] . dequant(W)[N,K]^T)
// W is MLX 8-bit affine: uint32 [N][K/4] (byte j of a word = element j),
// scales and biases bf16 [N][K/64], w = scale * q + bias. Tiles 64x64x32,
// 4 simdgroups (2x2) of 32x32, laid out as `gemm_h` (vision.metal).
// Requires K % 64 == 0, N even (N is bounds-checked), and lda, ldc, ldr and
// the C and R bindings 8-byte aligned.
// epi: 0 store, 1 C = acc + R (residual), 2 C = silu(R) * acc (SwiGLU).

struct QGemmParams {
    uint M, N, K;
    uint lda, ldc, ldr;
    uint epi;
};

kernel void qgemm(device const float* A [[buffer(0)]],
                  device const uint* W [[buffer(1)]],
                  device const ushort* S [[buffer(2)]],
                  device const ushort* Z [[buffer(3)]],
                  device const float* R [[buffer(4)]],
                  device float* C [[buffer(5)]],
                  constant QGemmParams& p [[buffer(6)]],
                  uint2 tg [[threadgroup_position_in_grid]],
                  uint tid [[thread_index_in_threadgroup]],
                  uint sg [[simdgroup_index_in_threadgroup]],
                  uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half As[GBM * HLD];
    threadgroup half Ws[GBN * HLD];
    const uint m0 = tg.y * GBM, n0 = tg.x * GBN;
    const uint sm = (sg / 2) * 32, sn = (sg % 2) * 32;
    const uint kw = p.K / 4, kg = p.K / 64;
    simdgroup_float8x8 acc[4][4];
    UNROLL for (uint i = 0; i < 4; ++i)
        UNROLL for (uint j = 0; j < 4; ++j) acc[i][j] = simdgroup_float8x8(0.0f);

    for (uint k0 = 0; k0 < p.K; k0 += GBK) {
        hgemm_load_a(A, p.lda, p.M, m0, k0, As, tid);
        UNROLL for (uint i = 0; i < 4; ++i) {
            uint idx = tid + i * 128;
            uint r = idx / 8, c = (idx % 8) * 4;
            uint n = n0 + r;
            half4 w = half4(0.0h);
            if (n < p.N) {
                uint word = W[ulong(n) * kw + (k0 + c) / 4];
                ulong gi = ulong(n) * kg + (k0 + c) / 64;
                float s = bf(S[gi]), b = bf(Z[gi]);
                w = half4(float4(uint4(word & 0xffu, (word >> 8) & 0xffu, (word >> 16) & 0xffu, word >> 24)) * s + b);
            }
            *(threadgroup half4*)(Ws + r * HLD + c) = w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        HGEMM_TILE(acc, As, Ws, sm, sn)
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const ushort2 fc = frag_coord(ushort(lane));
    UNROLL for (uint i = 0; i < 4; ++i) {
        const uint row = m0 + sm + i * 8 + fc.y;
        if (row >= p.M) continue;
        UNROLL for (uint j = 0; j < 4; ++j) {
            const uint col = n0 + sn + j * 8 + fc.x;
            if (col >= p.N) continue;
            float2 v = float2(acc[i][j].thread_elements()[0], acc[i][j].thread_elements()[1]);
            if (p.epi == 1) {
                float2 r = *(device const float2*)(R + ulong(row) * p.ldr + col);
                v.x += r.x;
                v.y += r.y;
            } else if (p.epi == 2) {
                float2 r = *(device const float2*)(R + ulong(row) * p.ldr + col);
                v.x = silu(r.x) * v.x;
                v.y = silu(r.y) * v.y;
            }
            *(device float2*)(C + ulong(row) * p.ldc + col) = v;
        }
    }
}

// ---------------------------------------------------------------------------
// RMSNorm over rows of width D with a bf16 weight, 256 threads per row.
// Input row r is X[r * stride + off] (selects e.g. the last row of each page).

struct RmsParams { uint D; float eps; uint stride; uint off; };

kernel void rmsnorm(device const float* X [[buffer(0)]],
                    device const ushort* w [[buffer(1)]],
                    device float* Y [[buffer(2)]],
                    constant RmsParams& p [[buffer(3)]],
                    uint row [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float red[8];
    device const float* x = X + (ulong(row) * p.stride + p.off) * p.D;
    float s = 0.0f;
    for (uint i = tid; i < p.D; i += 256) s += x[i] * x[i];
    float inv = precise::rsqrt(tg_sum(s, red, lane, sg, 8) / float(p.D) + p.eps);
    device float* y = Y + ulong(row) * p.D;
    for (uint i = tid; i < p.D; i += 256) y[i] = x[i] * inv * bf(w[i]);
}

// ---------------------------------------------------------------------------
// Gated DeltaNet, per row and per 128-channel slot of the qkv projection:
// depthwise causal conv (kernel 4) + SiLU, then q and k RMS-normalised per
// head (mlx: q * 1/128 * rms_norm(q, eps/128), k * 128^-1/2 * rms_norm(k)).
// Slot 0 also computes the gates: g = exp(-exp(A_log) * softplus(a + dt_bias)),
// beta = sigmoid(b). ab: [rows][32] = b (0..16) | a (16..32);
// gb: [rows][32] = g (0..16) | beta (16..32).

inline float gdn_finish(float acc, uint slot, float eps_n, threadgroup float* red, uint lane, uint sg) {
    float v = silu(acc);
    if (slot < 32) {
        float inv = precise::rsqrt(tg_sum(v * v, red, lane, sg, 4) / 128.0f + eps_n);
        v = (slot < 16 ? (1.0f / 128.0f) : 0.08838834764831845f) * (v * inv);
    }
    return v;
}

inline void gdn_gates(device const float* ab, device const ushort* alog, device const ushort* dtb, device float* gb, ulong row, uint h) {
    float b = ab[row * 32 + h], a = ab[row * 32 + 16 + h];
    float x = a + bf(dtb[h]);
    float sp = max(x, 0.0f) + log(1.0f + exp(-fabs(x)));  // softplus = logaddexp(x, 0)
    gb[row * 32 + h] = exp(-exp(bf(alog[h])) * sp);
    gb[row * 32 + 16 + h] = sigm(b);
}

struct GdnConvParams { uint L; float eps_n; };

// Prefill: rows are pages of L consecutive positions; grid (48 slots, rows), 128 threads.
kernel void gdn_conv(device const float* qkv [[buffer(0)]],
                     device const ushort* cw [[buffer(1)]],
                     device const float* ab [[buffer(2)]],
                     device const ushort* alog [[buffer(3)]],
                     device const ushort* dtb [[buffer(4)]],
                     device float* mix [[buffer(5)]],
                     device float* gb [[buffer(6)]],
                     constant GdnConvParams& p [[buffer(7)]],
                     uint2 tg [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float red[4];
    const uint slot = tg.x, row = tg.y, t = row % p.L, c = slot * 128 + tid;
    float acc = 0.0f;
    for (uint k = 0; k < 4; ++k) {
        if (t + k >= 3) acc += bf(cw[c * 4 + k]) * qkv[ulong(row + k - 3) * QKV_W + c];
    }
    mix[ulong(row) * QKV_W + c] = gdn_finish(acc, slot, p.eps_n, red, lane, sg);
    if (slot == 0 && tid < 16) gdn_gates(ab, alog, dtb, gb, row, tid);
}

// Decode: the conv window is the slot's last 3 pre-conv rows plus this
// step's row, and the window shifts by one. rp[r] = (slot, len, pos, src).
struct GdnDecParams { uint layer; float eps_n; };

kernel void gdn_conv_dec(device const float* qkv [[buffer(0)]],
                         device const ushort* cw [[buffer(1)]],
                         device const float* ab [[buffer(2)]],
                         device const ushort* alog [[buffer(3)]],
                         device const ushort* dtb [[buffer(4)]],
                         device float* mix [[buffer(5)]],
                         device float* gb [[buffer(6)]],
                         device float* conv [[buffer(7)]],
                         device const int4* rp [[buffer(8)]],
                         constant GdnDecParams& p [[buffer(9)]],
                         uint2 tg [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float red[4];
    const uint slot = tg.x, row = tg.y, c = slot * 128 + tid;
    device float* cs = conv + (ulong(rp[row].x) * 18 + p.layer) * 3 * QKV_W + c;
    float x0 = cs[0], x1 = cs[QKV_W], x2 = cs[2 * QKV_W], x3 = qkv[ulong(row) * QKV_W + c];
    float acc = 0.0f;
    acc += bf(cw[c * 4 + 0]) * x0;
    acc += bf(cw[c * 4 + 1]) * x1;
    acc += bf(cw[c * 4 + 2]) * x2;
    acc += bf(cw[c * 4 + 3]) * x3;
    cs[0] = x1;
    cs[QKV_W] = x2;
    cs[2 * QKV_W] = x3;
    mix[ulong(row) * QKV_W + c] = gdn_finish(acc, slot, p.eps_n, red, lane, sg);
    if (slot == 0 && tid < 16) gdn_gates(ab, alog, dtb, gb, row, tid);
}

// Prefill: copy each page's last 3 pre-conv qkv rows into its slot's conv state.
struct ConvSaveParams { uint L; uint layer; };

kernel void conv_save(device const float* qkv [[buffer(0)]],
                      device float* conv [[buffer(1)]],
                      device const uint* slots [[buffer(2)]],
                      constant ConvSaveParams& p [[buffer(3)]],
                      uint2 tg [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]]) {
    const uint j = tg.x, page = tg.y;
    device const float* src = qkv + (ulong(page) * p.L + p.L - 3 + j) * QKV_W;
    device float* dst = conv + ((ulong(slots[page]) * 18 + p.layer) * 3 + j) * QKV_W;
    for (uint c = tid; c < QKV_W; c += 256) dst[c] = src[c];
}

// One delta-rule step for one lane: 32 state elements of value row dv.
// S = g*S; kv = S.k; S += k * beta * (v - kv); out = S.q.
inline float gdn_step(thread float* s, device const float* q, device const float* k, float v, float gt, float bt) {
    float part[8];
    UNROLL for (uint pb = 0; pb < 8; ++pb) {
        float acc = 0.0f;
        UNROLL for (uint i = 0; i < 4; ++i) {
            uint e = pb * 4 + i;
            s[e] = s[e] * gt;
            acc += s[e] * k[e];
        }
        part[pb] = acc;
    }
    float kv = ((part[0] + part[1]) + (part[2] + part[3])) + ((part[4] + part[5]) + (part[6] + part[7]));
    kv += simd_shuffle_xor(kv, 1);
    kv += simd_shuffle_xor(kv, 2);
    float delta = (v - kv) * bt;
    UNROLL for (uint pb = 0; pb < 8; ++pb) {
        float acc = 0.0f;
        UNROLL for (uint i = 0; i < 4; ++i) {
            uint e = pb * 4 + i;
            s[e] = s[e] + k[e] * delta;
            acc += s[e] * q[e];
        }
        part[pb] = acc;
    }
    float out = ((part[0] + part[1]) + (part[2] + part[3])) + ((part[4] + part[5]) + (part[6] + part[7]));
    out += simd_shuffle_xor(out, 1);
    out += simd_shuffle_xor(out, 2);
    return out;
}

// Prefill recurrence from a zero state over each page's L rows.
// Grid (8, 16 heads, pages), 64 threads (2 simdgroups x 8 value rows).
// y: [rows][2048]; final state to the page's slot.
struct ScanParams { uint L; uint layer; uint slot_stride; };

kernel void gdn_scan(device const float* mix [[buffer(0)]],
                     device const float* gb [[buffer(1)]],
                     device float* Y [[buffer(2)]],
                     device float* St [[buffer(3)]],
                     device const uint* slots [[buffer(4)]],
                     constant ScanParams& p [[buffer(5)]],
                     uint3 tg [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint page = tg.z, h = tg.y;
    const uint dv = (tg.x * 2 + sg) * 8 + lane / 4, lr = lane % 4;
    const ulong r0 = ulong(page) * p.L;
    device const float* q = mix + r0 * QKV_W + h * 128 + lr * 32;
    device const float* k = q + 2048;
    device const float* v = mix + r0 * QKV_W + 4096 + h * 128 + dv;
    device const float* g = gb + r0 * 32 + h;
    device float* y = Y + r0 * 2048 + h * 128 + dv;
    float s[32];
    UNROLL for (uint e = 0; e < 32; ++e) s[e] = 0.0f;
    for (uint t = 0; t < p.L; ++t) {
        float out = gdn_step(s, q, k, v[0], g[0], g[16]);
        if (lr == 0) y[0] = out;
        q += QKV_W;
        k += QKV_W;
        v += QKV_W;
        y += 2048;
        g += 32;
    }
    device float* st = St + ulong(slots[page]) * p.slot_stride + ulong(p.layer) * GDN_STATE + (h * 128 + dv) * 128 + lr * 32;
    UNROLL for (uint e = 0; e < 32; ++e) st[e] = s[e];
}

// Decode: one recurrent step per row on its slot's state. Grid (8, 16, rows), 64 threads.
kernel void gdn_step_dec(device const float* mix [[buffer(0)]],
                         device const float* gb [[buffer(1)]],
                         device float* Y [[buffer(2)]],
                         device float* St [[buffer(3)]],
                         device const int4* rp [[buffer(4)]],
                         constant ScanParams& p [[buffer(5)]],
                         uint3 tg [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint row = tg.z, h = tg.y;
    const uint dv = (tg.x * 2 + sg) * 8 + lane / 4, lr = lane % 4;
    device float* st = St + ulong(rp[row].x) * p.slot_stride + ulong(p.layer) * GDN_STATE + (h * 128 + dv) * 128 + lr * 32;
    float s[32];
    UNROLL for (uint e = 0; e < 32; ++e) s[e] = st[e];
    device const float* q = mix + ulong(row) * QKV_W + h * 128 + lr * 32;
    float out = gdn_step(s, q, q + 2048, mix[ulong(row) * QKV_W + 4096 + h * 128 + dv], gb[ulong(row) * 32 + h], gb[ulong(row) * 32 + 16 + h]);
    if (lr == 0) Y[ulong(row) * 2048 + h * 128 + dv] = out;
    UNROLL for (uint e = 0; e < 32; ++e) st[e] = s[e];
}

// Speculative verify rounds (developer option, text.rs `Text::verify_round`):
// copies of gdn_conv_dec and gdn_step_dec that load a row's conv window or
// recurrent state from slot rs[r].x and store it to slot rs[r].y (a state
// bank: a pseudo-slot past the KV slots). The arithmetic is gdn_conv_dec's and
// gdn_step_dec's, line for line. One dispatch per strip position, so position
// j reads what position j - 1 stored.
kernel void gdn_conv_bank(device const float* qkv [[buffer(0)]],
                          device const ushort* cw [[buffer(1)]],
                          device const float* ab [[buffer(2)]],
                          device const ushort* alog [[buffer(3)]],
                          device const ushort* dtb [[buffer(4)]],
                          device float* mix [[buffer(5)]],
                          device float* gb [[buffer(6)]],
                          device float* conv [[buffer(7)]],
                          device const int4* rs [[buffer(8)]],
                          constant GdnDecParams& p [[buffer(9)]],
                          uint2 tg [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float red[4];
    const uint slot = tg.x, row = tg.y, c = slot * 128 + tid;
    device const float* src = conv + (ulong(rs[row].x) * 18 + p.layer) * 3 * QKV_W + c;
    device float* cs = conv + (ulong(rs[row].y) * 18 + p.layer) * 3 * QKV_W + c;
    float x0 = src[0], x1 = src[QKV_W], x2 = src[2 * QKV_W], x3 = qkv[ulong(row) * QKV_W + c];
    float acc = 0.0f;
    acc += bf(cw[c * 4 + 0]) * x0;
    acc += bf(cw[c * 4 + 1]) * x1;
    acc += bf(cw[c * 4 + 2]) * x2;
    acc += bf(cw[c * 4 + 3]) * x3;
    cs[0] = x1;
    cs[QKV_W] = x2;
    cs[2 * QKV_W] = x3;
    mix[ulong(row) * QKV_W + c] = gdn_finish(acc, slot, p.eps_n, red, lane, sg);
    if (slot == 0 && tid < 16) gdn_gates(ab, alog, dtb, gb, row, tid);
}

kernel void gdn_step_bank(device const float* mix [[buffer(0)]],
                          device const float* gb [[buffer(1)]],
                          device float* Y [[buffer(2)]],
                          device float* St [[buffer(3)]],
                          device const int4* rs [[buffer(4)]],
                          constant ScanParams& p [[buffer(5)]],
                          uint3 tg [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint row = tg.z, h = tg.y;
    const uint dv = (tg.x * 2 + sg) * 8 + lane / 4, lr = lane % 4;
    const ulong off = ulong(p.layer) * GDN_STATE + (h * 128 + dv) * 128 + lr * 32;
    device const float* src = St + ulong(rs[row].x) * p.slot_stride + off;
    device float* st = St + ulong(rs[row].y) * p.slot_stride + off;
    float s[32];
    UNROLL for (uint e = 0; e < 32; ++e) s[e] = src[e];
    device const float* q = mix + ulong(row) * QKV_W + h * 128 + lr * 32;
    float out = gdn_step(s, q, q + 2048, mix[ulong(row) * QKV_W + 4096 + h * 128 + dv], gb[ulong(row) * 32 + h], gb[ulong(row) * 32 + 16 + h]);
    if (lr == 0) Y[ulong(row) * 2048 + h * 128 + dv] = out;
    UNROLL for (uint e = 0; e < 32; ++e) st[e] = s[e];
}

// Copies whole recurrent slots as raw 32-bit words: slot pairs[i].x to slot
// pairs[i].y, n4 uint4 per slot (canonicalising a selected state bank back to
// the KV slot's own state). Grid (ceil(n4 / 256), pairs), 256 threads.
struct SlotCopyParams { uint n4; };

kernel void slot_copy(device uint4* buf [[buffer(0)]],
                      device const int2* pairs [[buffer(1)]],
                      constant SlotCopyParams& p [[buffer(2)]],
                      uint2 tg [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]]) {
    const uint i = tg.x * 256 + tid;
    if (i >= p.n4) return;
    const int2 pr = pairs[tg.y];
    buf[ulong(pr.y) * p.n4 + i] = buf[ulong(pr.x) * p.n4 + i];
}

// RMSNormGated: y = rms_norm(y, w) * silu(z) per 128-wide head, in place.
// Grid (16 heads, rows), 128 threads.
struct GatedNormParams { float eps; uint ldz; };

kernel void gated_norm(device float* Y [[buffer(0)]],
                       device const float* Zg [[buffer(1)]],
                       device const ushort* w [[buffer(2)]],
                       constant GatedNormParams& p [[buffer(3)]],
                       uint2 tg [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float red[4];
    const ulong i = ulong(tg.y) * 2048 + tg.x * 128 + tid;
    float y = Y[i];
    float inv = precise::rsqrt(tg_sum(y * y, red, lane, sg, 4) / 128.0f + p.eps);
    float x = y * inv * bf(w[tid]);
    Y[i] = silu(Zg[ulong(tg.y) * p.ldz + tg.x * 128 + tid]) * x;
}

// ---------------------------------------------------------------------------
// Full attention: q/k RMSNorm over 256 dims, interleaved MRoPE on the first
// 64 dims (theta 1e7, rotate_half pairing d <-> d+32; frequency i uses the
// height position if i%3==1, width if i%3==2 and i<30, else temporal), K and
// V written into the slot's f16 cache.
// Head slots per row: 0..7 query heads, 8..9 key heads, 10..11 value heads.
// KV cache: [slot][6 layers][2 heads][cap][256] f16.

inline float rope_norm(float x, float w, uint d, float eps, threadgroup float* buf, threadgroup float* red, uint lane, uint sg,
                       int3 pos, device const float* invf) {
    float xn = x * precise::rsqrt(tg_sum(x * x, red, lane, sg, 8) / 256.0f + eps) * w;
    buf[d] = xn;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d < 64) {
        uint i = d % 32;
        int ps = (i % 3 == 1) ? pos.y : (i % 3 == 2 && i < 30) ? pos.z : pos.x;
        float ang = float(ps) * invf[i];
        float c = precise::cos(ang), s = precise::sin(ang);
        xn = d < 32 ? xn * c - buf[d + 32] * s : xn * c + buf[d - 32] * s;
    }
    return xn;
}

struct PrepParams { uint L; uint cap; uint layer; float eps; };

// Prefill: grid (12, rows), 256 threads. Q out: [pages][8][L][256] f16.
kernel void attn_prep(device const float* qp [[buffer(0)]],
                      device const float* kv [[buffer(1)]],
                      device const ushort* qn [[buffer(2)]],
                      device const ushort* kn [[buffer(3)]],
                      device const int* posid [[buffer(4)]],
                      device const float* invf [[buffer(5)]],
                      device half* Q [[buffer(6)]],
                      device half* Kc [[buffer(7)]],
                      device half* Vc [[buffer(8)]],
                      device const uint* slots [[buffer(9)]],
                      constant PrepParams& p [[buffer(10)]],
                      uint2 tg [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float red[8];
    threadgroup float buf[256];
    const uint hs = tg.x, row = tg.y, page = row / p.L, t = row % p.L, d = tid;
    const ulong cb = ulong(slots[page]) * 6 + p.layer;
    if (hs >= 10) {
        uint vh = hs - 10;
        Vc[((cb * 2 + vh) * p.cap + t) * 256 + d] = half(kv[ulong(row) * 1024 + 512 + vh * 256 + d]);
        return;
    }
    float x = hs < 8 ? qp[ulong(row) * 4096 + hs * 512 + d] : kv[ulong(row) * 1024 + (hs - 8) * 256 + d];
    float w = bf(hs < 8 ? qn[d] : kn[d]);
    int3 pos = int3(posid[t], posid[p.L + t], posid[2 * p.L + t]);
    float xn = rope_norm(x, w, d, p.eps, buf, red, lane, sg, pos, invf);
    if (hs < 8) Q[((ulong(page) * 8 + hs) * p.L + t) * 256 + d] = half(xn);
    else Kc[((cb * 2 + hs - 8) * p.cap + t) * 256 + d] = half(xn);
}

// Decode: grid (12, rows), 256 threads. Q out: [rows][8][256] f32; K/V at
// position len of the row's slot; rope position pos on all three axes.
kernel void attn_prep_dec(device const float* qp [[buffer(0)]],
                          device const float* kv [[buffer(1)]],
                          device const ushort* qn [[buffer(2)]],
                          device const ushort* kn [[buffer(3)]],
                          device const int4* rp [[buffer(4)]],
                          device const float* invf [[buffer(5)]],
                          device float* Qd [[buffer(6)]],
                          device half* Kc [[buffer(7)]],
                          device half* Vc [[buffer(8)]],
                          constant PrepParams& p [[buffer(9)]],
                          uint2 tg [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float red[8];
    threadgroup float buf[256];
    const uint hs = tg.x, row = tg.y, d = tid;
    const int4 r = rp[row];
    const ulong cb = ulong(r.x) * 6 + p.layer;
    const uint t = uint(r.y);
    if (hs >= 10) {
        uint vh = hs - 10;
        Vc[((cb * 2 + vh) * p.cap + t) * 256 + d] = half(kv[ulong(row) * 1024 + 512 + vh * 256 + d]);
        return;
    }
    float x = hs < 8 ? qp[ulong(row) * 4096 + hs * 512 + d] : kv[ulong(row) * 1024 + (hs - 8) * 256 + d];
    float w = bf(hs < 8 ? qn[d] : kn[d]);
    float xn = rope_norm(x, w, d, p.eps, buf, red, lane, sg, int3(r.z), invf);
    if (hs < 8) Qd[(ulong(row) * 8 + hs) * 256 + d] = xn;
    else Kc[((cb * 2 + hs - 8) * p.cap + t) * 256 + d] = half(xn);
}

// Causal flash attention for prefill, head dim 256, GQA 4:1. Threadgroup:
// 32 queries of one head (8 per simdgroup), 16-key blocks of the page's
// cached K/V. Q fragments stay in registers; scores, softmax state and the
// output accumulator are f32 fragments (structure as vit_attention).
// Out: [rows][2048] f32 = softmax(QK^T/16) V * sigmoid(gate), gate from q_proj.
// Grid x counts 32-query blocks from block qb0.
struct FaParams { uint L; uint cap; uint layer; float scale; uint qb0; };

kernel void attn_prefill(device const half* Q [[buffer(0)]],
                         device const half* Kc [[buffer(1)]],
                         device const half* Vc [[buffer(2)]],
                         device const float* qp [[buffer(3)]],
                         device float* O [[buffer(4)]],
                         device const uint* slots [[buffer(5)]],
                         constant FaParams& p [[buffer(6)]],
                         uint3 tg [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]],
                         ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint BK = 16, D = 256, LD = D + 8;
    threadgroup half Ks[BK * LD];
    threadgroup half Vs[BK * LD];
    const uint h = tg.y, page = tg.z, kvh = h / 4;
    const uint qb = (tg.x + p.qb0) * 32, q0 = qb + sg * 8;
    const ushort2 fc = frag_coord(lane);
    // Rows past L read the next head's (finite) rows; their outputs are dropped.
    device const half* qptr = Q + ((ulong(page) * 8 + h) * p.L + q0) * D;
    const ulong kvb = ((ulong(slots[page]) * 6 + p.layer) * 2 + kvh) * p.cap * D;
    simdgroup_half8x8 qreg[32];
    UNROLL for (uint d = 0; d < 32; ++d) simdgroup_load(qreg[d], qptr + d * 8, D);
    simdgroup_float8x8 o[32];
    UNROLL for (uint d = 0; d < 32; ++d) o[d] = simdgroup_float8x8(0.0f);
    float m_i = -1e30f, l_i = 0.0f;
    const float sc = p.scale * M_LOG2E_F;
    const uint q = q0 + fc.y;
    const uint kend = min(qb + 32, p.L);
    for (uint kb = 0; kb < kend; kb += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < BK * D / 4; i += 128) {
            uint rr = i / (D / 4), c = (i % (D / 4)) * 4;
            uint k = kb + rr;
            bool ok = k < p.L;
            *(threadgroup half4*)(Ks + rr * LD + c) = ok ? *(device const half4*)(Kc + kvb + ulong(k) * D + c) : half4(0.0h);
            *(threadgroup half4*)(Vs + rr * LD + c) = ok ? *(device const half4*)(Vc + kvb + ulong(k) * D + c) : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 s[2] = {simdgroup_float8x8(0.0f), simdgroup_float8x8(0.0f)};
        UNROLL for (uint d = 0; d < 32; ++d) {
            UNROLL for (uint t = 0; t < 2; ++t) {
                simdgroup_half8x8 kf;
                simdgroup_load(kf, Ks + t * 8 * LD + d * 8, LD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s[t], qreg[d], kf, s[t]);
            }
        }
        float mx = -1e30f;
        UNROLL for (uint t = 0; t < 2; ++t) {
            UNROLL for (uint j = 0; j < 2; ++j) {
                uint key = kb + t * 8 + fc.x + j;
                float v = key <= q ? s[t].thread_elements()[j] * sc : -1e30f;
                s[t].thread_elements()[j] = v;
                mx = max(mx, v);
            }
        }
        mx = max(mx, simd_shuffle_xor(mx, 1));
        mx = max(mx, simd_shuffle_xor(mx, 8));
        const float m_new = max(m_i, mx);
        const float alpha = fast::exp2(m_i - m_new);
        float rs = 0.0f;
        UNROLL for (uint t = 0; t < 2; ++t) {
            UNROLL for (uint j = 0; j < 2; ++j) {
                float e = fast::exp2(s[t].thread_elements()[j] - m_new);
                s[t].thread_elements()[j] = e;
                rs += e;
            }
        }
        rs += simd_shuffle_xor(rs, 1);
        rs += simd_shuffle_xor(rs, 8);
        l_i = l_i * alpha + rs;
        m_i = m_new;
        UNROLL for (uint d = 0; d < 32; ++d) {
            o[d].thread_elements()[0] *= alpha;
            o[d].thread_elements()[1] *= alpha;
        }
        UNROLL for (uint t = 0; t < 2; ++t) {
            simdgroup_half8x8 pf;
            pf.thread_elements()[0] = half(s[t].thread_elements()[0]);
            pf.thread_elements()[1] = half(s[t].thread_elements()[1]);
            UNROLL for (uint d = 0; d < 32; ++d) {
                simdgroup_half8x8 vf;
                simdgroup_load(vf, Vs + t * 8 * LD + d * 8, LD);
                simdgroup_multiply_accumulate(o[d], pf, vf, o[d]);
            }
        }
    }
    if (q < p.L) {
        const float inv = 1.0f / l_i;
        const ulong row = ulong(page) * p.L + q;
        device float* out = O + row * 2048 + h * 256 + fc.x;
        device const float* gate = qp + row * 4096 + h * 512 + 256 + fc.x;
        UNROLL for (uint d = 0; d < 32; ++d) {
            float2 g = *(device const float2*)(gate + d * 8);
            float2 v = float2(o[d].thread_elements()[0], o[d].thread_elements()[1]) * inv;
            *(device float2*)(out + d * 8) = v * float2(sigm(g.x), sigm(g.y));
        }
    }
}

// Decode attention, split over fixed 'chunk'-key ranges (flash decoding).
// Grid (splits of the step's longest row, 2 kv heads, rows), 128 threads:
// simdgroup = one of the 4 query heads sharing the KV head, lane = 8 of the
// 256 dims; a split past the row's own keys returns at once. Splits depend
// only on the row's own length, so the result is batch invariant.
// part: [rows][8][nsplit][258] = (max, sum, o[256]) in base-2 exponent units;
// nsplit (the stride) covers the slot capacity. A record's payload starts 2
// floats in, so its vector stores go through packed_float4 (4-byte
// alignment): same values, same layout.
//
// Three kernels, bit for bit the same results (`Text::attn_kernels_bitwise_check`):
// `attn_dec`, one key at a time, and `attn_dec_pipe<G>` for G = 2 and 4,
// software-pipelined in groups of G keys: the K and V of the next group are
// loaded into registers before the current group is consumed, and the
// current group's scores (independent of each other) are computed before
// its online-softmax updates, which run one key at a time in key order.
// Each key's arithmetic (score, max, rescale, accumulate) is the same
// expression in the same order; only the loads move. Indices past the split
// are clamped to its last key, so every load is in range; those duplicates
// are never consumed. The pipelined kernels hold more registers (fewer
// threadgroups in flight), so the host picks per step by the step's working
// splits (`Text::attn_auto`).
struct DecAttnParams { uint cap; uint layer; uint chunk; uint nsplit; float scale; };

template <uint G>
kernel void attn_dec_pipe(device const float* Qd [[buffer(0)]],
                          device const half* Kc [[buffer(1)]],
                          device const half* Vc [[buffer(2)]],
                          device const int4* rp [[buffer(3)]],
                          device float* part [[buffer(4)]],
                          constant DecAttnParams& p [[buffer(5)]],
                          uint3 tg [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint row = tg.z, kvh = tg.y, split = tg.x, h = kvh * 4 + sg;
    const int4 r = rp[row];
    const uint nkeys = uint(r.y) + 1;
    const uint start = split * p.chunk;
    if (start >= nkeys) return;
    const uint end = min(nkeys, start + p.chunk);
    const ulong kvb = ((ulong(r.x) * 6 + p.layer) * 2 + kvh) * p.cap * 256 + lane * 8;
    device const half* kc = Kc + kvb;
    device const half* vc = Vc + kvb;
    const float sc = p.scale * M_LOG2E_F;
    device const float* qs = Qd + (ulong(row) * 8 + h) * 256 + lane * 8;
    float4 q0 = *(device const float4*)qs * sc, q1 = *(device const float4*)(qs + 4) * sc;
    float m = -1e30f, l = 0.0f;
    float4 o0 = 0.0f, o1 = 0.0f;
    half4 k0[G], k1[G], v0[G], v1[G];
    UNROLL for (uint j = 0; j < G; ++j) {
        const ulong at = ulong(min(start + j, end - 1)) * 256;
        k0[j] = *(device const half4*)(kc + at);
        k1[j] = *(device const half4*)(kc + at + 4);
        v0[j] = *(device const half4*)(vc + at);
        v1[j] = *(device const half4*)(vc + at + 4);
    }
    for (uint key = start; key < end; key += G) {
        half4 nk0[G], nk1[G], nv0[G], nv1[G];
        UNROLL for (uint j = 0; j < G; ++j) {
            const ulong at = ulong(min(key + G + j, end - 1)) * 256;
            nk0[j] = *(device const half4*)(kc + at);
            nk1[j] = *(device const half4*)(kc + at + 4);
            nv0[j] = *(device const half4*)(vc + at);
            nv1[j] = *(device const half4*)(vc + at + 4);
        }
        float s[G];
        UNROLL for (uint j = 0; j < G; ++j) s[j] = simd_sum(dot(q0, float4(k0[j])) + dot(q1, float4(k1[j])));
        UNROLL for (uint j = 0; j < G; ++j) {
            if (key + j < end) {
                float m_new = max(m, s[j]);
                float alpha = exp2(m - m_new), e = exp2(s[j] - m_new);
                l = l * alpha + e;
                m = m_new;
                o0 = o0 * alpha + e * float4(v0[j]);
                o1 = o1 * alpha + e * float4(v1[j]);
            }
        }
        UNROLL for (uint j = 0; j < G; ++j) {
            k0[j] = nk0[j];
            k1[j] = nk1[j];
            v0[j] = nv0[j];
            v1[j] = nv1[j];
        }
    }
    device float* pp = part + ((ulong(row) * 8 + h) * p.nsplit + split) * 258;
    if (lane == 0) {
        pp[0] = m;
        pp[1] = l;
    }
    *(device packed_float4*)(pp + 2 + lane * 8) = packed_float4(o0);
    *(device packed_float4*)(pp + 6 + lane * 8) = packed_float4(o1);
}

#define ATTN_DEC_PIPE(NAME, G)                                                                \
    template [[host_name(NAME)]] kernel void attn_dec_pipe<G>(                                \
        device const float* Qd [[buffer(0)]], device const half* Kc [[buffer(1)]],            \
        device const half* Vc [[buffer(2)]], device const int4* rp [[buffer(3)]],             \
        device float* part [[buffer(4)]], constant DecAttnParams& p [[buffer(5)]],            \
        uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],   \
        uint sg [[simdgroup_index_in_threadgroup]]);
ATTN_DEC_PIPE("attn_dec_pipe2", 2)
ATTN_DEC_PIPE("attn_dec_pipe4", 4)

kernel void attn_dec(device const float* Qd [[buffer(0)]],
                     device const half* Kc [[buffer(1)]],
                     device const half* Vc [[buffer(2)]],
                     device const int4* rp [[buffer(3)]],
                     device float* part [[buffer(4)]],
                     constant DecAttnParams& p [[buffer(5)]],
                     uint3 tg [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint row = tg.z, kvh = tg.y, split = tg.x, h = kvh * 4 + sg;
    const int4 r = rp[row];
    const uint nkeys = uint(r.y) + 1;
    const uint start = split * p.chunk;
    if (start >= nkeys) return;
    const uint end = min(nkeys, start + p.chunk);
    const ulong kvb = ((ulong(r.x) * 6 + p.layer) * 2 + kvh) * p.cap * 256 + lane * 8;
    const float sc = p.scale * M_LOG2E_F;
    device const float* qs = Qd + (ulong(row) * 8 + h) * 256 + lane * 8;
    float4 q0 = *(device const float4*)qs * sc, q1 = *(device const float4*)(qs + 4) * sc;
    float m = -1e30f, l = 0.0f;
    float4 o0 = 0.0f, o1 = 0.0f;
    for (uint key = start; key < end; ++key) {
        device const half* kp = Kc + kvb + ulong(key) * 256;
        float4 k0 = float4(*(device const half4*)kp), k1 = float4(*(device const half4*)(kp + 4));
        float s = simd_sum(dot(q0, k0) + dot(q1, k1));
        float m_new = max(m, s);
        float alpha = exp2(m - m_new), e = exp2(s - m_new);
        l = l * alpha + e;
        m = m_new;
        device const half* vp = Vc + kvb + ulong(key) * 256;
        o0 = o0 * alpha + e * float4(*(device const half4*)vp);
        o1 = o1 * alpha + e * float4(*(device const half4*)(vp + 4));
    }
    device float* pp = part + ((ulong(row) * 8 + h) * p.nsplit + split) * 258;
    if (lane == 0) {
        pp[0] = m;
        pp[1] = l;
    }
    *(device packed_float4*)(pp + 2 + lane * 8) = packed_float4(o0);
    *(device packed_float4*)(pp + 6 + lane * 8) = packed_float4(o1);
}

// Merge the splits of each (row, head) in split order, then apply the
// sigmoid output gate. Grid (8 heads, rows), 256 threads (one per dim).
kernel void attn_dec_combine(device const float* part [[buffer(0)]],
                             device const float* qp [[buffer(1)]],
                             device const int4* rp [[buffer(2)]],
                             device float* O [[buffer(3)]],
                             constant DecAttnParams& p [[buffer(4)]],
                             uint2 tg [[threadgroup_position_in_grid]],
                             uint d [[thread_index_in_threadgroup]]) {
    const uint h = tg.x, row = tg.y;
    const uint ns = (uint(rp[row].y) + p.chunk) / p.chunk;  // ceil((len + 1) / chunk)
    device const float* pp = part + (ulong(row) * 8 + h) * p.nsplit * 258;
    float M = -1e30f;
    for (uint s = 0; s < ns; ++s) M = max(M, pp[s * 258]);
    float l = 0.0f, o = 0.0f;
    for (uint s = 0; s < ns; ++s) {
        float f = exp2(pp[s * 258] - M);
        l += pp[s * 258 + 1] * f;
        o += pp[s * 258 + 2 + d] * f;
    }
    float g = qp[ulong(row) * 4096 + h * 512 + 256 + d];
    O[ulong(row) * 2048 + h * 256 + d] = o / l * sigm(g);
}

// ---------------------------------------------------------------------------
// Decode matrix-vector products with int8 weights, up to 8 rows per
// threadgroup (grid y = row blocks of 8). Each simdgroup owns 4 outputs; a
// lane covers 8 consecutive k per 256-wide step; f32 dequantisation and
// accumulation, then simd_sum. A row's result does not depend on the other
// rows in its block. Requires K % 256 == 0 and N % 8 == 0. (Staging the
// activations in threadgroup memory with 8 simdgroups per threadgroup was
// measured 2x slower: too few threadgroups for N = 1024, plus barriers.)

struct QmvParams { uint N, K, B; uint ldx, ldy, ldr; uint epi; uint nparts; };

struct Acc48 { float a[4][8]; };

inline Acc48 qmv_core(device const float* X, device const uint* W, device const ushort* S, device const ushort* Z,
                      uint n0, uint b0, uint nb, uint K, uint ldx, uint lane) {
    Acc48 r;
    UNROLL for (uint i = 0; i < 4; ++i) {
        UNROLL for (uint b = 0; b < 8; ++b) r.a[i][b] = 0.0f;
    }
    const uint kw = K / 4, kg = K / 64;
    for (uint k = lane * 8; k < K; k += 256) {
        float w[4][8];
        UNROLL for (uint i = 0; i < 4; ++i) {
            ulong n = n0 + i;
            uint lo = W[n * kw + k / 4], hi = W[n * kw + k / 4 + 1];
            ulong gi = n * kg + k / 64;
            float s = bf(S[gi]), b = bf(Z[gi]);
            UNROLL for (uint j = 0; j < 4; ++j) {
                w[i][j] = float((lo >> (8 * j)) & 0xffu) * s + b;
                w[i][4 + j] = float((hi >> (8 * j)) & 0xffu) * s + b;
            }
        }
        UNROLL for (uint b = 0; b < 8; ++b) {
            if (b < nb) {
                device const float* x = X + ulong(b0 + b) * ldx + k;
                float4 x0 = *(device const float4*)x, x1 = *(device const float4*)(x + 4);
                float xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
                UNROLL for (uint i = 0; i < 4; ++i) {
                    float a = r.a[i][b];
                    UNROLL for (uint j = 0; j < 8; ++j) a = fma(w[i][j], xv[j], a);
                    r.a[i][b] = a;
                }
            }
        }
    }
    UNROLL for (uint i = 0; i < 4; ++i) {
        UNROLL for (uint b = 0; b < 8; ++b) r.a[i][b] = simd_sum(r.a[i][b]);
    }
    return r;
}

// Grid (N/8, ceil(B/8)), 64 threads. epi as qgemm.
kernel void qmv(device const float* X [[buffer(0)]],
                device const uint* W [[buffer(1)]],
                device const ushort* S [[buffer(2)]],
                device const ushort* Z [[buffer(3)]],
                device const float* R [[buffer(4)]],
                device float* Y [[buffer(5)]],
                constant QmvParams& p [[buffer(6)]],
                uint2 tg [[threadgroup_position_in_grid]],
                uint lane [[thread_index_in_simdgroup]],
                uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint n0 = tg.x * 8 + sg * 4, b0 = tg.y * 8;
    const uint nb = min(8u, p.B - b0);
    Acc48 r = qmv_core(X, W, S, Z, n0, b0, nb, p.K, p.ldx, lane);
    if (lane != 0) return;
    UNROLL for (uint i = 0; i < 4; ++i) {
        UNROLL for (uint b = 0; b < 8; ++b) {
            if (b < nb) {
                ulong yi = ulong(b0 + b) * p.ldy + n0 + i;
                float v = r.a[i][b];
                if (p.epi == 1) v += R[ulong(b0 + b) * p.ldr + n0 + i];
                else if (p.epi == 2) v = silu(R[ulong(b0 + b) * p.ldr + n0 + i]) * v;
                Y[yi] = v;
            }
        }
    }
}

// Two decode products of the same input in one dispatch (fewer launches;
// each output is computed exactly as by `qmv`, so results are bitwise
// identical). mode 0: grid (N1/8 + N2/8, ceil(B/8)); threadgroups below
// N1/8 compute W1 -> Y1, the rest W2 -> Y2. mode 1 (SwiGLU, N1 == N2):
// grid (N1/8, ceil(B/8)); Y1 = silu(X W1^T) * (X W2^T).
struct QmvPairParams { uint N1, N2, K, B; uint ldx, ld1, ld2; uint mode; };

kernel void qmv_pair(device const float* X [[buffer(0)]],
                     device const uint* W1 [[buffer(1)]],
                     device const ushort* S1 [[buffer(2)]],
                     device const ushort* Z1 [[buffer(3)]],
                     device const uint* W2 [[buffer(4)]],
                     device const ushort* S2 [[buffer(5)]],
                     device const ushort* Z2 [[buffer(6)]],
                     device float* Y1 [[buffer(7)]],
                     device float* Y2 [[buffer(8)]],
                     constant QmvPairParams& p [[buffer(9)]],
                     uint2 tg [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint b0 = tg.y * 8;
    const uint nb = min(8u, p.B - b0);
    if (p.mode == 1) {
        const uint n0 = tg.x * 8 + sg * 4;
        Acc48 g = qmv_core(X, W1, S1, Z1, n0, b0, nb, p.K, p.ldx, lane);
        Acc48 u = qmv_core(X, W2, S2, Z2, n0, b0, nb, p.K, p.ldx, lane);
        if (lane != 0) return;
        UNROLL for (uint i = 0; i < 4; ++i) {
            UNROLL for (uint b = 0; b < 8; ++b) {
                if (b < nb) Y1[ulong(b0 + b) * p.ld1 + n0 + i] = silu(g.a[i][b]) * u.a[i][b];
            }
        }
        return;
    }
    const bool second = tg.x >= p.N1 / 8;
    const uint n0 = (second ? tg.x - p.N1 / 8 : tg.x) * 8 + sg * 4;
    Acc48 r = second ? qmv_core(X, W2, S2, Z2, n0, b0, nb, p.K, p.ldx, lane) : qmv_core(X, W1, S1, Z1, n0, b0, nb, p.K, p.ldx, lane);
    if (lane != 0) return;
    device float* Y = second ? Y2 : Y1;
    const uint ld = second ? p.ld2 : p.ld1;
    UNROLL for (uint i = 0; i < 4; ++i) {
        UNROLL for (uint b = 0; b < 8; ++b) {
            if (b < nb) Y[ulong(b0 + b) * ld + n0 + i] = r.a[i][b];
        }
    }
}

// lm_head fused with argmax: each threadgroup scans 64 vocabulary rows for
// up to 8 batch rows and writes its best (value, index) per row; ties keep
// the lowest index. Grid (N/64, ceil(B/8)), 64 threads.
kernel void qmv_argmax(device const float* X [[buffer(0)]],
                       device const uint* W [[buffer(1)]],
                       device const ushort* S [[buffer(2)]],
                       device const ushort* Z [[buffer(3)]],
                       device float* pv [[buffer(4)]],
                       device int* pi [[buffer(5)]],
                       constant QmvParams& p [[buffer(6)]],
                       uint2 tg [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float tv[2][8];
    threadgroup int ti[2][8];
    const uint b0 = tg.y * 8;
    const uint nb = min(8u, p.B - b0);
    float bv[8];
    int bi[8];
    UNROLL for (uint b = 0; b < 8; ++b) {
        bv[b] = -INFINITY;
        bi[b] = 0x7fffffff;
    }
    for (uint blk = 0; blk < 8; ++blk) {
        const uint n0 = tg.x * 64 + blk * 8 + sg * 4;
        Acc48 r = qmv_core(X, W, S, Z, n0, b0, nb, p.K, p.ldx, lane);
        UNROLL for (uint i = 0; i < 4; ++i) {
            UNROLL for (uint b = 0; b < 8; ++b) {
                if (r.a[i][b] > bv[b]) {
                    bv[b] = r.a[i][b];
                    bi[b] = int(n0 + i);
                }
            }
        }
    }
    if (lane == 0) {
        UNROLL for (uint b = 0; b < 8; ++b) {
            tv[sg][b] = bv[b];
            ti[sg][b] = bi[b];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < nb) {
        float v = tv[0][lane];
        int idx = ti[0][lane];
        for (uint s = 1; s < 2; ++s) {
            float cv = tv[s][lane];
            int ci = ti[s][lane];
            if (cv > v || (cv == v && ci < idx)) {
                v = cv;
                idx = ci;
            }
        }
        pv[ulong(b0 + lane) * p.nparts + tg.x] = v;
        pi[ulong(b0 + lane) * p.nparts + tg.x] = idx;
    }
}

// Final argmax per row over the partials. Grid (rows), 256 threads.
struct ArgmaxParams { uint nparts; };

kernel void argmax_reduce(device const float* pv [[buffer(0)]],
                          device const int* pi [[buffer(1)]],
                          device int* out [[buffer(2)]],
                          constant ArgmaxParams& p [[buffer(3)]],
                          uint row [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sv[256];
    threadgroup int si[256];
    float v = -INFINITY;
    int idx = 0x7fffffff;
    for (uint j = tid; j < p.nparts; j += 256) {
        float cv = pv[ulong(row) * p.nparts + j];
        int ci = pi[ulong(row) * p.nparts + j];
        if (cv > v || (cv == v && ci < idx)) {
            v = cv;
            idx = ci;
        }
    }
    sv[tid] = v;
    si[tid] = idx;
    for (uint w = 128; w > 0; w /= 2) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < w) {
            float cv = sv[tid + w];
            int ci = si[tid + w];
            if (cv > sv[tid] || (cv == sv[tid] && ci < si[tid])) {
                sv[tid] = cv;
                si[tid] = ci;
            }
        }
    }
    if (tid == 0) out[row] = si[0];
}

// Decode input embeddings: token of row r is tok[rp[r].w] (the previous
// step's output for this row). Grid (rows), 256 threads.
// The id is clamped to the vocabulary: the host checks every token it reads
// back, but the next step is already committed by then, so an invalid id
// (the argmax sentinel 0x7fffffff from non-finite logits) must not index
// past the table. The clamp leaves valid ids unchanged.
struct EmbedRowParams { uint D; uint vocab; };

kernel void embed_rows(device const int* tok [[buffer(0)]],
                       device const int4* rp [[buffer(1)]],
                       device const uint* qw [[buffer(2)]],
                       device const ushort* scales [[buffer(3)]],
                       device const ushort* biases [[buffer(4)]],
                       device float* out [[buffer(5)]],
                       constant EmbedRowParams& p [[buffer(6)]],
                       uint r [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]]) {
    const uint id = min(uint(tok[rp[r].w]), p.vocab - 1);
    const uint groups = p.D / 64;
    device float* dst = out + ulong(r) * p.D;
    for (uint i = tid; i < p.D; i += 256) {
        uint word = qw[ulong(id) * (p.D / 4) + i / 4];
        float q = float((word >> (8 * (i % 4))) & 0xffu);
        ulong g = ulong(id) * groups + i / 64;
        dst[i] = q * bf(scales[g]) + bf(biases[g]);
    }
}
