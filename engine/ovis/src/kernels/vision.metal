// OvisOCR2 vision encoder + visual-token embedding kernels.
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Activations are f32; weights are read in place from the mmapped
// safetensors file (bf16 for the ViT, MLX 8-bit affine for text embeddings).
// Matrix products use simdgroup_float8x8 (works on M1..M3; no Metal 4 tensor ops).

#include <metal_stdlib>
using namespace metal;

inline float bf(ushort b) { return as_type<float>(uint(b) << 16); }
inline float4 bf4(ushort4 b) { return float4(bf(b.x), bf(b.y), bf(b.z), bf(b.w)); }

inline float wload(device const ushort* w, uint i) { return bf(w[i]); }
inline float wload(device const float* w, uint i) { return w[i]; }
inline float4 wload4(device const ushort* w, uint i) { return bf4(*(device const ushort4*)(w + i)); }
inline float4 wload4(device const float* w, uint i) { return *(device const float4*)(w + i); }

// erf with ~1 ulp error. Polynomial from Norbert Juffa's faithfully rounded
// erff (https://stackoverflow.com/a/35148199, CC BY-SA 4.0), the one MLX's
// mlx/backend/metal/kernels/erf.h (MIT) uses; MLX ends the |a| > 0.9277 branch
// with -expm1f(r), this with 1 - exp(r), as engine/paddle's kernels.metal does.
inline float erf_f(float a) {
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

inline float gelu_tanh(float x) {
    const float k = 0.7978845608028654f; // sqrt(2/pi)
    return 0.5f * x * (1.0f + precise::tanh(k * (x + 0.044715f * x * x * x)));
}

inline float gelu_erf(float x) { return 0.5f * x * (1.0f + erf_f(x * 0.7071067811865476f)); }

// Loops over register-resident fragment arrays must be fully unrolled, or the
// arrays are indexed dynamically and placed in (slow) private memory.
#define UNROLL _Pragma("clang loop unroll(full)")

// Elements of an 8x8 simdgroup fragment held by `lane`: row fm, columns fn
// and fn + 1 (the layout MLX documents in steel/attn/mma.h). The 8 lanes
// that share a row differ only in lane bits 0 and 3.
inline ushort2 frag_coord(ushort lane) {
    ushort qid = lane / 4;
    ushort fm = (qid & 4) + ((lane / 2) % 4);
    ushort fn = (qid & 2) * 2 + (lane % 2) * 2;
    return ushort2(fn, fm);
}

// ---------------------------------------------------------------------------
// GEMM: C[M,N] = act(A[M,K] . W[N,K]^T + bias[N]) + R[(row % res_rows), N]
// Tiles 64x64x32, 4 simdgroups (2x2), each 32x32 = 4x4 8x8 fragments.
// Requires K % 32 == 0, N % 64 == 0, lda/ldw/ldc multiples of 4.

struct GemmParams {
    uint M, N, K;
    uint lda, ldc;
    uint res_rows;   // 0 = no residual
    uint act;        // 0 none, 1 gelu_tanh, 2 gelu_erf
    uint has_bias;
};

constant constexpr uint GBM = 64, GBN = 64, GBK = 32, GPAD = 36;

template <typename WT>
kernel void gemm(device const float* A [[buffer(0)]],
                 device const WT* W [[buffer(1)]],
                 device const WT* bias [[buffer(2)]],
                 device const float* R [[buffer(3)]],
                 device float* C [[buffer(4)]],
                 constant GemmParams& p [[buffer(5)]],
                 uint2 tg [[threadgroup_position_in_grid]],
                 uint tid [[thread_index_in_threadgroup]],
                 uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sh[2 * GBM * GPAD];
    threadgroup float* As = sh;
    threadgroup float* Ws = sh + GBM * GPAD;
    const uint m0 = tg.y * GBM, n0 = tg.x * GBN;
    const uint sm = (sg / 2) * 32, sn = (sg % 2) * 32;
    simdgroup_float8x8 acc[4][4];
    for (uint i = 0; i < 4; ++i)
        for (uint j = 0; j < 4; ++j) acc[i][j] = simdgroup_float8x8(0.0f);

    for (uint k0 = 0; k0 < p.K; k0 += GBK) {
        for (uint i = 0; i < 4; ++i) {
            uint idx = tid + i * 128;      // 512 float4 per tile
            uint r = idx / 8, c = (idx % 8) * 4;
            uint row = m0 + r;
            float4 a = row < p.M ? *(device const float4*)(A + ulong(row) * p.lda + k0 + c) : float4(0.0f);
            *(threadgroup float4*)(As + r * GPAD + c) = a;
            float4 w = wload4(W, (n0 + r) * p.K + k0 + c);
            *(threadgroup float4*)(Ws + r * GPAD + c) = w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < GBK; kk += 8) {
            simdgroup_float8x8 a[4], b[4];
            for (uint i = 0; i < 4; ++i) simdgroup_load(a[i], As + (sm + i * 8) * GPAD + kk, GPAD);
            for (uint j = 0; j < 4; ++j) simdgroup_load(b[j], Ws + (sn + j * 8) * GPAD + kk, GPAD, ulong2(0, 0), true);
            for (uint i = 0; i < 4; ++i)
                for (uint j = 0; j < 4; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* Cs = sh; // 64x64 staging
    for (uint i = 0; i < 4; ++i)
        for (uint j = 0; j < 4; ++j) simdgroup_store(acc[i][j], Cs + (sm + i * 8) * GBN + sn + j * 8, GBN);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < GBM * GBN; e += 128) {
        uint r = e / GBN, c = e % GBN;
        uint row = m0 + r, col = n0 + c;
        if (row >= p.M) continue;
        float v = Cs[e];
        if (p.has_bias) v += wload(bias, col);
        if (p.act == 1) v = gelu_tanh(v);
        else if (p.act == 2) v = gelu_erf(v);
        if (p.res_rows) v += R[ulong(row % p.res_rows) * p.ldc + col];
        C[ulong(row) * p.ldc + col] = v;
    }
}

template [[host_name("gemm_bf16")]] kernel void gemm<ushort>(
    device const float*, device const ushort*, device const ushort*, device const float*, device float*,
    constant GemmParams&, uint2, uint, uint);
template [[host_name("gemm_f32")]] kernel void gemm<float>(
    device const float*, device const float*, device const float*, device const float*, device float*,
    constant GemmParams&, uint2, uint, uint);

// Same contract as `gemm`, but tiles are staged in threadgroup memory as
// half (A converted from f32, W from bf16) with f32 accumulation. Inputs to
// these GEMMs are LayerNorm/GELU/attention outputs whose magnitudes stay far
// inside half range; the residual stream stays f32.
//
// Shared with `qgemm` (text.metal): both tiles are row-major with 32 k per
// row (the weight tile n-major, as in memory, written with 8-byte stores and
// transposed on fragment load), 10 KB of threadgroup memory in all, and the
// epilogue runs on the accumulator fragments in registers (no staging of the
// output tile). Each output element accumulates its k products in 8-wide
// fragment steps in ascending k, so results do not depend on M, on the tile
// a row falls in, or on the other rows.
// Further requires lda, ldc and the C and R bindings to be 8-byte aligned.

constant constexpr uint HLD = GBK + 8;  // tile row stride (halves)

// As[r][c] = half(A[m0 + r][k0 + c]) for the 64 x 32 tile; rows >= M are 0.
inline void hgemm_load_a(device const float* A, uint lda, uint M, uint m0, uint k0, threadgroup half* As, uint tid) {
    UNROLL for (uint i = 0; i < 4; ++i) {
        uint idx = tid + i * 128;
        uint r = idx / 8, c = (idx % 8) * 4;
        uint row = m0 + r;
        float4 a = row < M ? *(device const float4*)(A + ulong(row) * lda + k0 + c) : float4(0.0f);
        *(threadgroup half4*)(As + r * HLD + c) = half4(a);
    }
}

// acc[i][j] += As[sm + 8i ..][kk ..] . Ws[sn + 8j ..][kk ..]^T for kk = 0, 8, 16, 24.
#define HGEMM_TILE(acc, As, Ws, sm, sn)                                                                        \
    UNROLL for (uint kk = 0; kk < GBK; kk += 8) {                                                            \
        simdgroup_half8x8 fa[4], fb[4];                                                                      \
        UNROLL for (uint i = 0; i < 4; ++i) simdgroup_load(fa[i], As + (sm + i * 8) * HLD + kk, HLD);         \
        UNROLL for (uint j = 0; j < 4; ++j) simdgroup_load(fb[j], Ws + (sn + j * 8) * HLD + kk, HLD, ulong2(0, 0), true); \
        UNROLL for (uint i = 0; i < 4; ++i)                                                                  \
            UNROLL for (uint j = 0; j < 4; ++j) simdgroup_multiply_accumulate(acc[i][j], fa[i], fb[j], acc[i][j]); \
    }

template <typename WT>
kernel void gemm_h(device const float* A [[buffer(0)]],
                   device const WT* W [[buffer(1)]],
                   device const WT* bias [[buffer(2)]],
                   device const float* R [[buffer(3)]],
                   device float* C [[buffer(4)]],
                   constant GemmParams& p [[buffer(5)]],
                   uint2 tg [[threadgroup_position_in_grid]],
                   uint tid [[thread_index_in_threadgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half As[GBM * HLD];
    threadgroup half Ws[GBN * HLD];
    const uint m0 = tg.y * GBM, n0 = tg.x * GBN;
    const uint sm = (sg / 2) * 32, sn = (sg % 2) * 32;
    simdgroup_float8x8 acc[4][4];
    UNROLL for (uint i = 0; i < 4; ++i)
        UNROLL for (uint j = 0; j < 4; ++j) acc[i][j] = simdgroup_float8x8(0.0f);

    for (uint k0 = 0; k0 < p.K; k0 += GBK) {
        hgemm_load_a(A, p.lda, p.M, m0, k0, As, tid);
        UNROLL for (uint i = 0; i < 4; ++i) {
            uint idx = tid + i * 128;
            uint r = idx / 8, c = (idx % 8) * 4;
            float4 w = wload4(W, (n0 + r) * p.K + k0 + c);
            *(threadgroup half4*)(Ws + r * HLD + c) = half4(w);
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
            float2 v = float2(acc[i][j].thread_elements()[0], acc[i][j].thread_elements()[1]);
            if (p.has_bias) {
                v.x += wload(bias, col);
                v.y += wload(bias, col + 1);
            }
            if (p.act == 1) {
                v.x = gelu_tanh(v.x);
                v.y = gelu_tanh(v.y);
            } else if (p.act == 2) {
                v.x = gelu_erf(v.x);
                v.y = gelu_erf(v.y);
            }
            if (p.res_rows) {
                float2 r = *(device const float2*)(R + ulong(row % p.res_rows) * p.ldc + col);
                v.x += r.x;
                v.y += r.y;
            }
            *(device float2*)(C + ulong(row) * p.ldc + col) = v;
        }
    }
}

template [[host_name("gemm_h_bf16")]] kernel void gemm_h<ushort>(
    device const float*, device const ushort*, device const ushort*, device const float*, device float*,
    constant GemmParams&, uint2, uint, uint, uint);

// ---------------------------------------------------------------------------
// LayerNorm over rows of width D (bf16 weight and bias), 256 threads per row.

struct NormParams { uint D; float eps; };

inline float tg_sum(float v, threadgroup float* red, uint lane, uint sg, uint nsg) {
    v = simd_sum(v);
    if (lane == 0) red[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t = 0.0f;
    for (uint i = 0; i < nsg; ++i) t += red[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return t;
}

kernel void layernorm(device const float* X [[buffer(0)]],
                      device const ushort* g [[buffer(1)]],
                      device const ushort* b [[buffer(2)]],
                      device float* Y [[buffer(3)]],
                      constant NormParams& p [[buffer(4)]],
                      uint row [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float red[8];
    device const float* x = X + ulong(row) * p.D;
    float s = 0.0f;
    for (uint i = tid; i < p.D; i += 256) s += x[i];
    float mean = tg_sum(s, red, lane, sg, 8) / float(p.D);
    float v = 0.0f;
    for (uint i = tid; i < p.D; i += 256) { float d = x[i] - mean; v += d * d; }
    float var = tg_sum(v, red, lane, sg, 8) / float(p.D);
    float inv = precise::rsqrt(var + p.eps);
    device float* y = Y + ulong(row) * p.D;
    for (uint i = tid; i < p.D; i += 256) y[i] = (x[i] - mean) * inv * bf(g[i]) + bf(b[i]);
}

// ---------------------------------------------------------------------------
// Split fused qkv [rows, 3*H*64] into head-major Q, K, V [page][H][N][64],
// applying the 2D rotary embedding to Q and K. rope: [N][64] = 32 cos, 32 sin.
// T is the storage type of Q, K, V (float, or half for the mixed path).

struct RopeParams { uint N; uint H; uint rows; };

template <typename T>
kernel void vit_rope_split(device const float* qkv [[buffer(0)]],
                           device const float* rope [[buffer(1)]],
                           device T* Q [[buffer(2)]],
                           device T* K [[buffer(3)]],
                           device T* V [[buffer(4)]],
                           constant RopeParams& p [[buffer(5)]],
                           uint gid [[thread_position_in_grid]]) {
    uint d = gid % 32;
    uint h = (gid / 32) % p.H;
    uint row = gid / (32 * p.H);
    if (row >= p.rows) return;
    uint page = row / p.N, n = row % p.N;
    uint width = p.H * 64;
    device const float* src = qkv + ulong(row) * 3 * width + h * 64;
    float c = rope[n * 64 + d], s = rope[n * 64 + 32 + d];
    ulong dst = ((ulong(page) * p.H + h) * p.N + n) * 64;
    float q1 = src[d], q2 = src[d + 32];
    Q[dst + d] = T(q1 * c - q2 * s);
    Q[dst + d + 32] = T(q2 * c + q1 * s);
    float k1 = src[width + d], k2 = src[width + d + 32];
    K[dst + d] = T(k1 * c - k2 * s);
    K[dst + d + 32] = T(k2 * c + k1 * s);
    V[dst + d] = T(src[2 * width + d]);
    V[dst + d + 32] = T(src[2 * width + d + 32]);
}

#define ROPE_SPLIT(NAME, T)                                                           \
    template [[host_name(NAME)]] kernel void vit_rope_split<T>(                       \
        device const float*, device const float*, device T*, device T*, device T*, \
        constant RopeParams&, uint);
ROPE_SPLIT("vit_rope_split_f32", float)
ROPE_SPLIT("vit_rope_split_f16", half)

// ---------------------------------------------------------------------------
// Bidirectional flash attention for the ViT, head_dim 64, following the
// structure of MLX's steel attention (MIT licence): scores, softmax state
// and the output accumulator stay in registers as 8x8 f32 simdgroup
// fragments, with no threadgroup round trip between the two products.
// Threadgroup: BQ queries of one (page, head) in 4 simdgroups; 32-key blocks.
// Output head-interleaved: O[page*N + q][h*64 + d].

struct AttnParams { uint N; uint H; float scale; };

// T: storage and operand type of Q/K/V (float, or half on the mixed path);
// scores, softmax and accumulation are always f32, and P is rounded to T for
// the P*V product. Fragments are read with simdgroup_load (K transposed on
// load). QF: 8-query fragments per simdgroup (BQ = 32 * QF queries per
// threadgroup); with QF > 1 the query fragments are re-read from threadgroup
// memory instead of being held in registers.
template <typename T, uint QF, uint BK>
kernel void vit_attention(device const T* Q [[buffer(0)]],
                          device const T* K [[buffer(1)]],
                          device const T* V [[buffer(2)]],
                          device float* O [[buffer(3)]],
                          constant AttnParams& p [[buffer(4)]],
                          uint3 tg [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]],
                          ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint BQ = 4 * QF * 8, D = 64;
    constexpr uint LD = D + 16 / sizeof(T);  // row stride of the Q, K and V blocks: [row][d]
    typedef vec<T, 4> T4;
    typedef simdgroup_matrix<T, 8, 8> mfrag;
    threadgroup T Qs[BQ * LD];
    threadgroup T Ks[BK * LD];
    threadgroup T Vs[BK * LD];
    const uint h = tg.y, page = tg.z;
    const ulong base = (ulong(page) * p.H + h) * p.N * D;
    const uint qb = tg.x * BQ;
    const ushort2 fc = frag_coord(lane);

    // Query block into threadgroup memory; with one query fragment per
    // simdgroup it is also held in registers.
    for (uint i = tid; i < BQ * D / 4; i += 128) {
        uint r = i / (D / 4), c = (i % (D / 4)) * 4;
        uint q = qb + r;
        *(threadgroup T4*)(Qs + r * LD + c) = q < p.N ? *(device const T4*)(Q + base + ulong(q) * D + c) : T4(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mfrag qreg[QF == 1 ? 8 : 1];
    if (QF == 1) {
        UNROLL for (uint d = 0; d < 8; ++d) simdgroup_load(qreg[d], Qs + sg * 8 * LD + d * 8, LD);
    }

    simdgroup_float8x8 o[QF][8];
    float m_i[QF], l_i[QF];
    UNROLL for (uint a = 0; a < QF; ++a) {
        UNROLL for (uint d = 0; d < 8; ++d) o[a][d] = simdgroup_float8x8(0.0f);
        m_i[a] = -1e30f;  // finite: fast::exp2 has no defined result at -inf
        l_i[a] = 0.0f;
    }
    const float sc = p.scale * M_LOG2E_F;

    for (uint kb = 0; kb < p.N; kb += BK) {
        const bool full = kb + BK <= p.N;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < BK * D / 4; i += 128) {
            uint rr = i / (D / 4), c = (i % (D / 4)) * 4;
            uint k = kb + rr;
            bool ok = full || k < p.N;
            *(threadgroup T4*)(Ks + rr * LD + c) = ok ? *(device const T4*)(K + base + ulong(k) * D + c) : T4(0);
            *(threadgroup T4*)(Vs + rr * LD + c) = ok ? *(device const T4*)(V + base + ulong(k) * D + c) : T4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s[QF][BK / 8];
        UNROLL for (uint a = 0; a < QF; ++a) {
            UNROLL for (uint t = 0; t < BK / 8; ++t) s[a][t] = simdgroup_float8x8(0.0f);
        }
        UNROLL for (uint d = 0; d < 8; ++d) {
            mfrag qf[QF];
            UNROLL for (uint a = 0; a < QF; ++a) {
                if (QF == 1) qf[a] = qreg[d];
                else simdgroup_load(qf[a], Qs + (sg * QF + a) * 8 * LD + d * 8, LD);
            }
            UNROLL for (uint t = 0; t < BK / 8; ++t) {
                mfrag kf;
                simdgroup_load(kf, Ks + t * 8 * LD + d * 8, LD, ulong2(0, 0), true);
                UNROLL for (uint a = 0; a < QF; ++a) simdgroup_multiply_accumulate(s[a][t], qf[a], kf, s[a][t]);
            }
        }
        // Online softmax (base 2) over this lane's row of each query
        // fragment: 2 scores per 8x8 fragment.
        UNROLL for (uint a = 0; a < QF; ++a) {
            float mx = -1e30f;
            UNROLL for (uint t = 0; t < BK / 8; ++t) {
                UNROLL for (uint j = 0; j < 2; ++j) {
                    float v = (full || kb + t * 8 + fc.x + j < p.N) ? s[a][t].thread_elements()[j] * sc : -1e30f;
                    s[a][t].thread_elements()[j] = v;
                    mx = max(mx, v);
                }
            }
            mx = max(mx, simd_shuffle_xor(mx, 1));
            mx = max(mx, simd_shuffle_xor(mx, 8));
            const float m_new = max(m_i[a], mx);
            // fast::exp2: arguments are <= 0 and results feed f32 sums; the
            // parity tests bound the end-to-end effect.
            const float alpha = fast::exp2(m_i[a] - m_new);
            float rs = 0.0f;
            UNROLL for (uint t = 0; t < BK / 8; ++t) {
                UNROLL for (uint j = 0; j < 2; ++j) {
                    float e = fast::exp2(s[a][t].thread_elements()[j] - m_new);
                    s[a][t].thread_elements()[j] = e;
                    rs += e;
                }
            }
            rs += simd_shuffle_xor(rs, 1);
            rs += simd_shuffle_xor(rs, 8);
            l_i[a] = l_i[a] * alpha + rs;
            m_i[a] = m_new;
            UNROLL for (uint d = 0; d < 8; ++d) {
                o[a][d].thread_elements()[0] *= alpha;
                o[a][d].thread_elements()[1] *= alpha;
            }
        }
        UNROLL for (uint t = 0; t < BK / 8; ++t) {
            mfrag pf[QF];
            UNROLL for (uint a = 0; a < QF; ++a) {
                pf[a].thread_elements()[0] = T(s[a][t].thread_elements()[0]);
                pf[a].thread_elements()[1] = T(s[a][t].thread_elements()[1]);
            }
            UNROLL for (uint d = 0; d < 8; ++d) {
                mfrag vf;
                simdgroup_load(vf, Vs + t * 8 * LD + d * 8, LD);
                UNROLL for (uint a = 0; a < QF; ++a) simdgroup_multiply_accumulate(o[a][d], pf[a], vf, o[a][d]);
            }
        }
    }
    UNROLL for (uint a = 0; a < QF; ++a) {
        const uint q = qb + (sg * QF + a) * 8 + fc.y;
        if (q < p.N) {
            const float inv = 1.0f / l_i[a];
            device float* out = O + (ulong(page) * p.N + q) * (p.H * D) + h * D + fc.x;
            UNROLL for (uint d = 0; d < 8; ++d) {
                *(device float2*)(out + d * 8) = float2(o[a][d].thread_elements()[0], o[a][d].thread_elements()[1]) * inv;
            }
        }
    }
}

#define VIT_ATTENTION(NAME, T, QF, BK)                                                         \
    template [[host_name(NAME)]] kernel void vit_attention<T, QF, BK>(                         \
        device const T*, device const T*, device const T*, device float*, constant AttnParams&, \
        uint3, uint, ushort, ushort);
// Measured on one page (31824 patches, M3 Max, f16), GPU s per block:
// QF=1/BK=32 0.322, QF=2/BK=32 0.295, QF=2/BK=64 0.450, QF=1/BK=64 0.331;
// MLX's fused bf16 attention on the same shape in the same window: 0.290.
// f32 with QF=2 needs 34 KiB of threadgroup memory (limit 32 KiB).
VIT_ATTENTION("vit_attention_f32", float, 1, 32)
VIT_ATTENTION("vit_attention_f16", half, 2, 32)

// ---------------------------------------------------------------------------
// Input embeddings for a batch of pages with one fixed prompt layout:
// row r of page b is the vision feature (r - img_start) when
// img_start <= r < img_start + n_img, else the MLX 8-bit affine
// (group 64) embedding of ids[r]. Out: [pages][L][D].

struct EmbedParams { uint L; uint D; uint img_start; uint n_img; };

kernel void embed_tokens(device const int* ids [[buffer(0)]],
                         device const uint* qw [[buffer(1)]],
                         device const ushort* scales [[buffer(2)]],
                         device const ushort* biases [[buffer(3)]],
                         device const float* vis [[buffer(4)]],
                         device float* out [[buffer(5)]],
                         constant EmbedParams& p [[buffer(6)]],
                         uint2 tg [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
    uint r = tg.x, b = tg.y;
    device float* dst = out + (ulong(b) * p.L + r) * p.D;
    if (r >= p.img_start && r < p.img_start + p.n_img) {
        device const float* src = vis + (ulong(b) * p.n_img + (r - p.img_start)) * p.D;
        for (uint i = tid; i < p.D; i += 256) dst[i] = src[i];
        return;
    }
    uint id = uint(ids[r]);
    uint groups = p.D / 64;
    for (uint i = tid; i < p.D; i += 256) {
        uint word = qw[ulong(id) * (p.D / 4) + i / 4];
        float q = float((word >> (8 * (i % 4))) & 0xffu);
        ulong g = ulong(id) * groups + i / 64;
        dst[i] = q * bf(scales[g]) + bf(biases[g]);
    }
}
