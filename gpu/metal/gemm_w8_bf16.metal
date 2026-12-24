/* Metal 4 Neural Accelerator (NAX) W8A16-BF16 GEMM & Decode GEMV kernels.
 *
 * Weights W are row-major int8_t [R][K] (exact .pkf int8 values unpacked once
 * on model load; half the memory of FP16) with per-row FP32 scales ws[R] in F.
 * Activations A are row-major bfloat [T][K] (full FP32 exponent range, zero
 * activation quantization overhead, hardware-accelerated int8 x bfloat -> float
 * via mpp::tensor_ops::matmul2d on Apple10+ Neural Accelerators).
 *
 * Flags:
 *   bit 0 (1):   add bias F[bias_off + r]
 *   bit 1 (2):   residual add OutF[t * os + r] (FP32 output mode only)
 *   bit 2 (4):   ReLU
 *   bit 3 (8):   SiLU
 *   bit 4 (16):  GELU
 *   bit 5 (32):  write bfloat to OutBF[t * os + r] instead of float OutF
 *   bit 6 (64):  SwishR (GigaAM)
 *   bit 7 (128): SwishL (GigaAM)
 */
#include "mtl_defs.h"

struct GemmW8Args {
    uint R;
    uint K;
    uint T;
    uint os;
    uint w_off;     /* byte offset into W buffer (64-byte aligned, stored as uint64? use w_off_q = byte_off >> 4) */
    uint w_off_hi;  /* high 32 bits of byte offset into W (supports >4 GB weight buffers) */
    uint ws_off;    /* float offset into F buffer */
    uint bias_off;  /* float offset into F buffer */
    uint flags;
};

template <int SM, int SN, int NSG>
inline void gemm_w8_bf16_impl(
    device int8_t       *W_base,
    device const float  *F,
    device bfloat       *A,
    device float        *OutF,
    device bfloat       *OutBF,
    constant GemmW8Args &p,
    uint2 tgid)
{
    const uint r0 = tgid.x * SM;
    const uint t0 = tgid.y * SN;
    if (r0 >= p.R || t0 >= p.T) return;

    const ulong w_byte = ((ulong)p.w_off_hi << 32) | (ulong)p.w_off;
    device int8_t *W = W_base + w_byte;

    constexpr auto desc = matmul2d_descriptor(
        SM, SN, static_cast<int>(dynamic_extent),
        false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    auto tW = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        W, dextents<int32_t, 2>((int)p.K, (int)p.R));
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        A, dextents<int32_t, 2>((int)p.K, (int)p.T));

    auto acc = op.template get_destination_cooperative_tensor<decltype(tW), decltype(tA), float>();

    if (r0 + SM <= p.R && t0 + SN <= p.T) {
        auto sW = tW.template slice<dynamic_extent, SM>(0, (int)r0);
        auto sA = tA.template slice<dynamic_extent, SN>(0, (int)t0);
        op.run(sW, sA, acc);
    } else {
        auto sW = tW.slice(0, (int)r0);
        auto sA = tA.slice(0, (int)t0);
        op.run(sW, sA, acc);
    }

    const uint flags     = p.flags;
    const bool has_bias  = (flags & 1u) != 0u;
    const bool do_add    = (flags & 2u) != 0u;
    const bool has_act   = (flags & (4u | 8u | 16u | 64u | 128u)) != 0u;
    const bool out_bf16  = (flags & 32u) != 0u;

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            uint tt = t0 + (uint)idx[0];
            uint rr = r0 + (uint)idx[1];
            if (tt < p.T && rr < p.R) {
                float v = acc[i] * F[p.ws_off + rr];
                if (has_bias) v += F[p.bias_off + rr];
                if (has_act)  v = mtl_act_flags(v, flags);
                ulong oidx = (ulong)tt * (ulong)p.os + (ulong)rr;
                if (out_bf16) {
                    OutBF[oidx] = (bfloat)v;
                } else {
                    if (do_add) v += OutF[oidx];
                    OutF[oidx] = v;
                }
            }
        }
    }
}

kernel void gemm_w8_bf16_128x64(
    device int8_t       *W     [[buffer(0)]],
    device const float  *F     [[buffer(1)]],
    device bfloat       *A     [[buffer(2)]],
    device float        *OutF  [[buffer(3)]],
    device bfloat       *OutBF [[buffer(4)]],
    constant GemmW8Args &p     [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{ gemm_w8_bf16_impl<128, 64, 4>(W, F, A, OutF, OutBF, p, tgid); }

kernel void gemm_w8_bf16_64x64(
    device int8_t       *W     [[buffer(0)]],
    device const float  *F     [[buffer(1)]],
    device bfloat       *A     [[buffer(2)]],
    device float        *OutF  [[buffer(3)]],
    device bfloat       *OutBF [[buffer(4)]],
    constant GemmW8Args &p     [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{ gemm_w8_bf16_impl<64, 64, 4>(W, F, A, OutF, OutBF, p, tgid); }

kernel void gemm_w8_bf16_64x32(
    device int8_t       *W     [[buffer(0)]],
    device const float  *F     [[buffer(1)]],
    device bfloat       *A     [[buffer(2)]],
    device float        *OutF  [[buffer(3)]],
    device bfloat       *OutBF [[buffer(4)]],
    constant GemmW8Args &p     [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{ gemm_w8_bf16_impl<64, 32, 4>(W, F, A, OutF, OutBF, p, tgid); }

kernel void gemm_w8_bf16_64x16(
    device int8_t       *W     [[buffer(0)]],
    device const float  *F     [[buffer(1)]],
    device bfloat       *A     [[buffer(2)]],
    device float        *OutF  [[buffer(3)]],
    device bfloat       *OutBF [[buffer(4)]],
    constant GemmW8Args &p     [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{ gemm_w8_bf16_impl<64, 16, 4>(W, F, A, OutF, OutBF, p, tgid); }

kernel void gemm_w8_bf16_32x16(
    device int8_t       *W     [[buffer(0)]],
    device const float  *F     [[buffer(1)]],
    device bfloat       *A     [[buffer(2)]],
    device float        *OutF  [[buffer(3)]],
    device bfloat       *OutBF [[buffer(4)]],
    constant GemmW8Args &p     [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{ gemm_w8_bf16_impl<32, 16, 2>(W, F, A, OutF, OutBF, p, tgid); }

kernel void gemm_w8_bf16_16x16(
    device int8_t       *W     [[buffer(0)]],
    device const float  *F     [[buffer(1)]],
    device bfloat       *A     [[buffer(2)]],
    device float        *OutF  [[buffer(3)]],
    device bfloat       *OutBF [[buffer(4)]],
    constant GemmW8Args &p     [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{ gemm_w8_bf16_impl<16, 16, 1>(W, F, A, OutF, OutBF, p, tgid); }

/* Deterministic Split-K W8A16-BF16 NAX GEMM for decode batches (T <= 16,
 * small R / large K such as down/o/qkv projections). Splits K into sk chunks
 * (each a multiple of 256) to saturate all GPU cores (e.g. 80 cores on M5 Ultra),
 * then reduces partials in exact ascending split order for bit-for-bit determinism.
 * Grid: (R / 16, 1, sk), TG: (32, 1, 1) (1 simdgroup/TG). */
struct GemmSplitKArgs {
    uint R;
    uint K;
    uint T;
    uint os;
    uint w_off;
    uint w_off_hi;
    uint ws_off;
    uint bias_off;
    uint flags;
    uint sk;
    uint k_chunk;
};

kernel void gemm_w8_bf16_splitk_16x16(
    device int8_t           *W_base [[buffer(0)]],
    device bfloat           *A      [[buffer(1)]],
    device float            *Part   [[buffer(2)]],
    constant GemmSplitKArgs &p      [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint r0    = tgid.x * 16u;
    const uint sp    = tgid.z;
    const uint k_beg = sp * p.k_chunk;
    const uint k_end = min(k_beg + p.k_chunk, p.K);
    if (r0 >= p.R || k_beg >= k_end) return;

    const ulong w_byte = ((ulong)p.w_off_hi << 32) | (ulong)p.w_off;
    device int8_t *W = W_base + w_byte;

    constexpr auto desc = matmul2d_descriptor(
        16, 16, 256,
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<1>> op;

    auto tW = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        W, dextents<int32_t, 2>((int)p.K, (int)p.R));
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        A, dextents<int32_t, 2>((int)p.K, (int)p.T));
    auto acc = op.template get_destination_cooperative_tensor<decltype(tW), decltype(tA), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    if (p.T == 16u) {
        for (uint k = k_beg; k < k_end; k += 256u) {
            auto sW = tW.template slice<256, 16>((int)k, (int)r0);
            auto sA = tA.template slice<256, 16>((int)k, 0);
            op.run(sW, sA, acc);
        }
    } else {
        for (uint k = k_beg; k < k_end; k += 256u) {
            auto sW = tW.template slice<256, 16>((int)k, (int)r0);
            auto sA = tA.slice((int)k, 0);
            op.run(sW, sA, acc);
        }
    }

    const ulong pbase = (ulong)sp * (ulong)p.T * (ulong)p.R;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            uint tt = (uint)idx[0];
            uint rr = r0 + (uint)idx[1];
            if (tt < p.T && rr < p.R)
                Part[pbase + (ulong)tt * (ulong)p.R + (ulong)rr] = acc[i];
        }
    }
}

/* Deterministic Split-K reduction + scale/bias/act/residual epilogue.
 * Grid: ((T * R + 255) / 256, 1, 1), TG: (256, 1, 1). */
kernel void gemm_w8_bf16_splitk_reduce(
    device const float      *Part  [[buffer(0)]],
    device const float      *F     [[buffer(1)]],
    device float            *OutF  [[buffer(2)]],
    device bfloat           *OutBF [[buffer(3)]],
    constant GemmSplitKArgs &p     [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    const ulong N = (ulong)p.T * (ulong)p.R;
    if ((ulong)gid >= N) return;
    const uint tt = gid / p.R;
    const uint rr = gid - tt * p.R;

    float sum = 0.0f;
    for (uint sp = 0u; sp < p.sk; sp++)
        sum += Part[(ulong)sp * N + (ulong)gid];

    float v = sum * F[p.ws_off + rr];
    if (p.flags & 1u) v += F[p.bias_off + rr];
    if (p.flags & (4u | 8u | 16u | 64u | 128u)) v = mtl_act_flags(v, p.flags);
    const ulong oidx = (ulong)tt * (ulong)p.os + (ulong)rr;
    if (p.flags & 32u) {
        OutBF[oidx] = (bfloat)v;
    } else {
        if (p.flags & 2u) v += OutF[oidx];
        OutF[oidx] = v;
    }
}

/* High-bandwidth T=1 GEMV (16-byte coalesced vector loads per lane; 1017 GB/s on M5 Ultra).
 * Grid: ((R + 3) / 4, 1, 1), TG: (128, 1, 1) (4 simdgroups, 1 row per simdgroup). */
kernel void gemv_w8_bf16_t1(
    device const char4  *W_base [[buffer(0)]],
    device const float  *F      [[buffer(1)]],
    device const bfloat *A      [[buffer(2)]],
    device float        *OutF   [[buffer(3)]],
    device bfloat       *OutBF  [[buffer(4)]],
    constant GemmW8Args &p      [[buffer(5)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint lane   [[thread_index_in_simdgroup]],
    uint sg     [[simdgroup_index_in_threadgroup]])
{
    const uint row = tgid_x * 4u + sg;
    if (row >= p.R) return;
    const ulong w_byte = ((ulong)p.w_off_hi << 32) | (ulong)p.w_off;
    device const char4   *wr = W_base + (w_byte >> 2) + (ulong)row * (ulong)(p.K >> 2);
    device const bfloat4 *A4 = (device const bfloat4 *)A;
    const uint K4     = p.K >> 2;
    const uint K4_vec = K4 & ~127u; /* full 128-char4 (512-byte) waves across 32 lanes */

    float acc = 0.0f;
    for (uint base = lane * 4u; base < K4_vec; base += 128u) {
        float4 w0 = float4(wr[base + 0u]);
        float4 w1 = float4(wr[base + 1u]);
        float4 w2 = float4(wr[base + 2u]);
        float4 w3 = float4(wr[base + 3u]);
        float4 a0 = float4(A4[base + 0u]);
        float4 a1 = float4(A4[base + 1u]);
        float4 a2 = float4(A4[base + 2u]);
        float4 a3 = float4(A4[base + 3u]);
        acc += dot(w0, a0) + dot(w1, a1) + dot(w2, a2) + dot(w3, a3);
    }
    for (uint k4 = K4_vec + lane; k4 < K4; k4 += 32u) {
        acc += dot(float4(wr[k4]), float4(A4[k4]));
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        float v = acc * F[p.ws_off + row];
        if (p.flags & 1u) v += F[p.bias_off + row];
        if (p.flags & (4u | 8u | 16u | 64u | 128u)) v = mtl_act_flags(v, p.flags);
        if (p.flags & 32u) {
            OutBF[row] = (bfloat)v;
        } else {
            if (p.flags & 2u) v += OutF[row];
            OutF[row] = v;
        }
    }
}

/* Cast FP32 [N] -> bfloat [N] with optional activation (act: 0..5).
 * Grid: ((N + 255) / 256, 1, 1), TG: (256, 1, 1). */
struct CastArgs {
    uint N;
    uint act;
};

kernel void cast_f32_bf16(
    device const float *X     [[buffer(0)]],
    device bfloat      *OutBF [[buffer(1)]],
    constant CastArgs  &p     [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.N) return;
    float v = X[gid];
    if (p.act != 0u) v = mtl_act_mode(v, p.act);
    OutBF[gid] = (bfloat)v;
}
