/* Qwen3-ASR and Qwen3-ForcedAligner audio encoder CUDA kernels (sm_80+, PTX 7.0).
 *
 * Reuses layernorm (LayerNorm+Q8), quant_q8 (GELU+Q8), and gemm_q8_mma_* from
 * the shared bundle, and adds Qwen3's batched 2D Conv subsampling stem,
 * chunk-periodic positional embedding add, and windowed TF32 FlashAttention:
 *
 *   qw_conv0_gelu_q8      : batched 2D 3x3 stride-2 pad-1 conv + bias + GELU + fused PK_Q8
 *   qw_im2col_copy_q8     : batched 2D 3x3 stride-2 pad-1 im2col over pre-quantized PK_Q8
 *   qw_im2col_q8          : fused batched 2D 3x3 stride-2 pad-1 im2col + PK_Q8 (qb=32) quantize
 *   qw_enc_add_pos        : in-place sinusoidal positional embedding add (t % T3)
 *   qw_enc_attn_tf32_dk64 : 1-warp sm_80+ TF32 windowed bidirectional FlashAttention (dk=64)
 */
#include "cu_defs.cuh"

typedef struct __attribute__((aligned(16))) {
    float x, y, z, w;
} qw_f4_t;

static __device__ inline float qwe_lane4_max(float v) {
    v = fmaxf_cu(v, shfl_bfly_f32(v, 2u));
    v = fmaxf_cu(v, shfl_bfly_f32(v, 1u));
    return v;
}

static __device__ inline float qwe_lane4_sum(float v) {
    v = add_rn(v, shfl_bfly_f32(v, 2u));
    v = add_rn(v, shfl_bfly_f32(v, 1u));
    return v;
}

static __device__ inline void qwe_mma_tf32_acc(
    float &d0, float &d1, float &d2, float &d3,
    u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

/* ---------------------------------------------------- qw_conv0_gelu_q8 --- */
/* Batched 2D 3x3 stride-2 pad-1 conv (Cin=1 -> Cout=C, C % 32 == 0) + bias +
 * exact GELU + fused warp-level PK_Q8 (qb=32) quantization directly into
 * OutU[B][To][Fo][C/4] and OutD[B][To][Fo][C/32]. Zero shared memory, zero
 * barriers, 3.55x smaller s1 buffer (fits in L2), bit-exact to ref!
 * Grid: ((C + 63) / 64, Fo, B * ((To + 3) / 4)), Block: (64, 1, 1). */
extern "C" __global__ void qw_conv0_gelu_q8(
    const float *In, const float *Params, u32 *OutU, float *OutD,
    u32 B, u32 Ti, u32 Fi, u32 C, u32 w_off, u32 b_off)
{
    u32 tid   = tid_x();
    u32 warp  = tid >> 5u;       /* 0 or 1 -> 2 consecutive qb=32 blocks per CTA */
    u32 lane  = tid & 31u;       /* 0..31 -> 1 channel per lane */
    u32 nb_c  = C >> 5u;
    u32 c_blk = cta_x() * 2u + warp;
    u32 c     = c_blk * 32u + lane;
    u32 f     = cta_y();
    u32 To    = (Ti + 1u) >> 1u;
    u32 Fo    = (Fi + 1u) >> 1u;
    u32 ntb   = (To + 3u) >> 2u;
    u32 bz    = cta_z();
    u32 bi    = bz / ntb;
    u32 t     = (bz - bi * ntb) * 4u;
    if (c_blk >= nb_c || bi >= B || f >= Fo) return;

    const float *in_b = In + (u64)bi * Ti * Fi;
    u32 wbase = w_off + c * 9u;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    if (t > 0u && f > 0u && t * 2u + 7u < Ti && f * 2u + 1u < Fi) {
        u32 stride = 2u * Fi;
        for (u32 di = 0u; di < 3u; di++) {
            for (u32 dj = 0u; dj < 3u; dj++) {
                u32 idx = (2u * t + di - 1u) * Fi + (2u * f + dj - 1u);
                float w = Params[wbase + 3u * di + dj];
                #pragma unroll
                for (u32 u = 0u; u < 4u; u++)
                    acc[u] = fma_rn(w, in_b[idx + u * stride], acc[u]);
            }
        }
    } else {
        for (u32 di = 0u; di < 3u; di++) {
            for (u32 dj = 0u; dj < 3u; dj++) {
                u32 fi = 2u * f + dj - 1u;
                if (fi >= Fi) continue;
                float w = Params[wbase + 3u * di + dj];
                #pragma unroll
                for (u32 u = 0u; u < 4u; u++) {
                    u32 ti = 2u * (t + u) + di - 1u;
                    if (ti < Ti)
                        acc[u] = fma_rn(w, in_b[ti * Fi + fi], acc[u]);
                }
            }
        }
    }

    float bias     = Params[b_off + c];
    float min_amax = bits_to_f32(0x03000000u);
    #pragma unroll
    for (u32 u = 0u; u < 4u; u++) {
        if (t + u >= To) continue;
        float v = cu_act_mode(add_rn(acc[u], bias), 3u);
        u32 bad = is_nonfinite(v) ? 1u : 0u;
        float m = bad ? 0.0f : fabsf_cu(v);
        m = fmaxf_cu(m, shfl_bfly_f32(m, 16u)); bad |= shfl_bfly_u32(bad, 16u);
        m = fmaxf_cu(m, shfl_bfly_f32(m,  8u)); bad |= shfl_bfly_u32(bad,  8u);
        m = fmaxf_cu(m, shfl_bfly_f32(m,  4u)); bad |= shfl_bfly_u32(bad,  4u);
        m = fmaxf_cu(m, shfl_bfly_f32(m,  2u)); bad |= shfl_bfly_u32(bad,  2u);
        m = fmaxf_cu(m, shfl_bfly_f32(m,  1u)); bad |= shfl_bfly_u32(bad,  1u);

        u32 qb = 0u;
        float d = 0.0f;
        if (!bad && m >= min_amax) {
            d = div_rn(m, 127.0f);
            float id = div_rn(127.0f, m);
            qb = (u32)clamp_i32(rni_s32(mul_rn(v, id)), -127, 127) & 0xFFu;
        }
        u32 p2 = qb | (shfl_bfly_u32(qb, 1u) << 8u);
        u32 p4 = p2 | (shfl_bfly_u32(p2, 2u) << 16u);
        u64 g_blk = (((u64)bi * To + (t + u)) * Fo + f) * nb_c + c_blk;
        if ((lane & 3u) == 0u)
            OutU[g_blk * 8u + (lane >> 2u)] = p4;
        if (lane == 0u)
            OutD[g_blk] = d;
    }
}

/* --------------------------------------------------- qw_im2col_copy_q8 --- */
/* Batched 2D 3x3 stride-2 pad-1 im2col over pre-quantized PK_Q8 (qb=32) input
 * InU[B][Ti][Fi][C/4], InD[B][Ti][Fi][C/32] -> OutU[B*To*Fo][9*C/4], OutD[...].
 * Pure coalesced 32-byte copies with zero float/quantization math.
 * Grid: (9 * ((nb_c + 15) / 16), Fo, B * To), Block: (128, 1, 1). */
extern "C" __global__ void qw_im2col_copy_q8(
    const u32 *InU, const float *InD, u32 *OutU, float *OutD,
    u32 B, u32 Ti, u32 Fi, u32 C)
{
    u32 tid    = tid_x();
    u32 nb_c   = C >> 5u;
    u32 cgx    = (nb_c + 15u) >> 4u;
    u32 bx     = cta_x();
    u32 tap    = bx / cgx;
    u32 c_tile = bx - tap * cgx;
    u32 c_blk  = c_tile * 16u + (tid >> 3u);
    u32 lane8  = tid & 7u;
    if (c_blk >= nb_c) return;

    u32 To = (Ti + 1u) >> 1u;
    u32 Fo = (Fi + 1u) >> 1u;
    u32 f  = cta_y();
    u32 bz = cta_z();
    u32 bi = bz / To;
    u32 t  = bz - bi * To;
    if (bi >= B || f >= Fo || tap >= 9u) return;

    u32 row   = bz * Fo + f;
    u64 d_blk = (u64)row * (9u * nb_c) + (u64)tap * nb_c + c_blk;

    u32 dt = tap / 3u;
    u32 df = tap - dt * 3u;
    u32 ti = 2u * t + dt - 1u;
    u32 fi = 2u * f + df - 1u;
    if (ti >= Ti || fi >= Fi) {
        OutU[d_blk * 8u + lane8] = 0u;
        if (lane8 == 0u) OutD[d_blk] = 0.0f;
        return;
    }

    u64 s_blk = (((u64)bi * Ti + ti) * Fi + fi) * nb_c + c_blk;
    OutU[d_blk * 8u + lane8] = InU[s_blk * 8u + lane8];
    if (lane8 == 0u) OutD[d_blk] = InD[s_blk];
}

/* -------------------------------------------------------- qw_im2col_q8 --- */
/* Fused batched 2D 3x3 stride-2 pad-1 im2col + PK_Q8 (qb=32) quantization.
 * In:   [B][Ti][Fi][C]   (C % 32 == 0, nb_c = C / 32)
 * OutU: [B * To * Fo][9 * C / 4]
 * OutD: [B * To * Fo][9 * nb_c]
 * Every thread in a CTA shares (bi, t, f, tap) for 100% coalesced 128-bit
 * loads and uniform zero-padding fast-exit.
 * Grid: (9 * ((nb_c + 15) / 16), Fo, B * To), Block: (128, 1, 1). */
extern "C" __global__ void qw_im2col_q8(
    const float *In, u32 *OutU, float *OutD,
    u32 B, u32 Ti, u32 Fi, u32 C)
{
    u32 tid    = tid_x();
    u32 nb_c   = C >> 5u;
    u32 cgx    = (nb_c + 15u) >> 4u;
    u32 bx     = cta_x();
    u32 tap    = bx / cgx;
    u32 c_tile = bx - tap * cgx;
    u32 c_blk  = c_tile * 16u + (tid >> 3u);
    u32 lane8  = tid & 7u;
    bool valid = c_blk < nb_c;

    u32 To = (Ti + 1u) >> 1u;
    u32 Fo = (Fi + 1u) >> 1u;
    u32 f  = cta_y();
    u32 bz = cta_z();
    u32 bi = bz / To;
    u32 t  = bz - bi * To;
    if (bi >= B || f >= Fo || tap >= 9u) return;

    u32 row   = bz * Fo + f;
    u64 g_blk = (u64)row * (9u * nb_c) + (u64)tap * nb_c + c_blk;

    u32 dt = tap / 3u;
    u32 df = tap - dt * 3u;
    u32 ti = 2u * t + dt - 1u;
    u32 fi = 2u * f + df - 1u;
    if (ti >= Ti || fi >= Fi) {
        if (valid) {
            OutU[g_blk * 8u + lane8] = 0u;
            if (lane8 == 0u) OutD[g_blk] = 0.0f;
        }
        return;
    }

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    if (valid) {
        u64 idx = (((u64)bi * Ti + ti) * Fi + fi) * C + (c_blk * 32u + lane8 * 4u);
        qw_f4_t v = *(const qw_f4_t *)(In + idx);
        v0 = v.x; v1 = v.y; v2 = v.z; v3 = v.w;
    }
    cu_quant8_group(v0, v1, v2, v3, lane8,
                    valid ? &OutU[g_blk * 8u + lane8] : (u32 *)0,
                    valid ? &OutD[g_blk] : (float *)0,
                    valid);
}

/* ------------------------------------------------------ qw_enc_add_pos --- */
/* In-place chunk-periodic sinusoidal positional embedding add:
 *   X[t * D + d] += Params[pos_off + (t % T3) * D + d]
 * Grid: (A, 1, 1), Block: (256, 1, 1). */
extern "C" __global__ void qw_enc_add_pos(
    float *X, const float *Params,
    u32 A, u32 D, u32 T3, u32 pos_off)
{
    u32 t = cta_x();
    if (t >= A) return;
    u32 tid    = tid_x();
    u32 p_base = pos_off + (t % T3) * D;
    u64 x_base = (u64)t * D;
    for (u32 d = tid; d < D; d += 256u)
        X[x_base + d] = add_rn(X[x_base + d], Params[p_base + d]);
}

/* ----------------------------------------------- qw_enc_attn_tf32_dk64 --- */
/* 1-warp sm_80+ TF32 Tensor Core windowed bidirectional FlashAttention (dk=64).
 * Window w covers frames [w*W, min((w+1)*W, A)).
 * Supports packed QKV (Q = buf, K = buf + D, V = buf + 2*D, S_in = 3*D) or
 * separate Q, K, V (S_in = D). When Au != NULL, writes fused PK_Q8 qb=32
 * directly into (Au, Ad); otherwise writes FP32 to Out[A][D].
 * Shared memory: sK[16][64] + sV[16][64] = 8 KB, zero bar.sync!
 * Grid: (H, (W + 15) / 16, (A + W - 1) / W), Block: (32, 1, 1). */
extern "C" __global__ void qw_enc_attn_tf32_dk64(
    const float *Q, const float *K, const float *V,
    float *Out, u32 *Au, float *Ad,
    u32 A, u32 D, u32 S_in, u32 W, float scale)
{
    __shared__ float sK[16][64];
    __shared__ float sV[16][64];

    u32 lane    = tid_x();       /* 0..31 (single warp!) */
    u32 gid     = lane >> 2u;    /* 0..7 */
    u32 tig     = lane & 3u;     /* 0..3 */
    u32 h       = cta_x();
    u32 i0      = cta_y() * 16u;
    u32 w_start = cta_z() * W;
    if (w_start >= A) return;
    u32 w_len   = A - w_start;
    if (w_len > W) w_len = W;
    if (i0 >= w_len) return;

    u32 ho = h * 64u;
    u32 ld_c4 = lane & 15u;      /* 0..15 f4_t along dk=64 */
    u32 ld_r0 = lane >> 4u;      /* 0 or 1 */
    u64 gK    = cvta_global_u64(K);
    u64 gV    = cvta_global_u64(V);
    u32 sk_base = cvta_shared_u32(&sK[0][0]);
    u32 sv_base = cvta_shared_u32(&sV[0][0]);

    /* Issue async load of K[0..15] while Q loads into TF32 registers! */
    #pragma unroll
    for (u32 rs = 0u; rs < 16u; rs += 2u) {
        u32 r   = rs + ld_r0;
        u32 rg  = w_start + ((r < w_len) ? r : (w_len - 1u));
        u32 swc = ld_c4 ^ ((r & 3u) << 1u);
        cp_async16(sk_base + (r * 64u + swc * 4u) * 4u,
                   gK + (((u64)rg * S_in + ho + ld_c4 * 4u) << 2u));
    }
    cp_async_commit();

    float sc_log2 = mul_rn(scale, 1.4426950408889634f);
    u32 qr0 = w_start + ((i0 + gid < w_len)      ? (i0 + gid)      : (w_len - 1u));
    u32 qr1 = w_start + ((i0 + gid + 8u < w_len) ? (i0 + gid + 8u) : (w_len - 1u));
    u64 qb0 = (u64)qr0 * S_in + ho;
    u64 qb1 = (u64)qr1 * S_in + ho;

    u32 q[8][4];
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        q[k][0] = cvt_tf32(mul_rn(Q[qb0 + (u32)k * 8u + tig],      sc_log2));
        q[k][1] = cvt_tf32(mul_rn(Q[qb1 + (u32)k * 8u + tig],      sc_log2));
        q[k][2] = cvt_tf32(mul_rn(Q[qb0 + (u32)k * 8u + tig + 4u], sc_log2));
        q[k][3] = cvt_tf32(mul_rn(Q[qb1 + (u32)k * 8u + tig + 4u], sc_log2));
    }

    float o[8][4];
    #pragma unroll
    for (int n = 0; n < 8; n++)
        o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;

    float m0 = -3.402823466e38f, m1 = -3.402823466e38f;
    float l0 = 0.0f, l1 = 0.0f;

    u32 b4      = gid * 4u;
    u32 s_lo    = b4 + (tig >> 1u);
    u32 s_hi    = b4 + 2u + (tig >> 1u);
    bool odd    = (tig & 1u) != 0u;
    u32 ldm_row = lane & 7u;
    u32 ldm_hlf = (lane >> 3u) & 1u;
    u32 vswz    = tig << 3u;

    for (u32 j0 = 0u; j0 < w_len; j0 += 16u) {
        cp_async_wait0();
        sync_warp();

        #pragma unroll
        for (u32 rs = 0u; rs < 16u; rs += 2u) {
            u32 r   = rs + ld_r0;
            u32 rg  = w_start + ((j0 + r < w_len) ? (j0 + r) : (w_len - 1u));
            u32 swc = ld_c4 ^ ((r & 3u) << 1u);
            cp_async16(sv_base + (r * 64u + swc * 4u) * 4u,
                       gV + (((u64)rg * S_in + ho + ld_c4 * 4u) << 2u));
        }
        cp_async_commit();

        float s[2][4];
        #pragma unroll
        for (int nt = 0; nt < 2; nt++) {
            s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
            u32 r_ld = (u32)nt * 8u + ldm_row;
            u32 swz  = (r_ld & 3u) << 1u;
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                u32 c4   = ((u32)k * 2u + ldm_hlf) ^ swz;
                u32 addr = sk_base + (r_ld * 64u + c4 * 4u) * 4u;
                float f0, f1;
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                    : "=f"(f0), "=f"(f1) : "r"(addr)
                );
                qwe_mma_tf32_acc(s[nt][0], s[nt][1], s[nt][2], s[nt][3],
                                 q[k][0], q[k][1], q[k][2], q[k][3],
                                 cvt_tf32(f0), cvt_tf32(f1));
            }
            if (j0 + (u32)nt * 8u + tig * 2u >= w_len)      { s[nt][0] = -3.402823466e38f; s[nt][2] = -3.402823466e38f; }
            if (j0 + (u32)nt * 8u + tig * 2u + 1u >= w_len) { s[nt][1] = -3.402823466e38f; s[nt][3] = -3.402823466e38f; }
        }

        float rm0 = qwe_lane4_max(fmaxf_cu(fmaxf_cu(s[0][0], s[0][1]), fmaxf_cu(s[1][0], s[1][1])));
        float rm1 = qwe_lane4_max(fmaxf_cu(fmaxf_cu(s[0][2], s[0][3]), fmaxf_cu(s[1][2], s[1][3])));
        float mn0 = fmaxf_cu(m0, rm0);
        float mn1 = fmaxf_cu(m1, rm1);
        float a0  = (j0 > 0u) ? ex2_approx(sub_rn(m0, mn0)) : 0.0f;
        float a1  = (j0 > 0u) ? ex2_approx(sub_rn(m1, mn1)) : 0.0f;

        float rs0 = 0.0f, rs1 = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 2; nt++) {
            bool v0 = (j0 + (u32)nt * 8u + tig * 2u) < w_len;
            bool v1 = (j0 + (u32)nt * 8u + tig * 2u + 1u) < w_len;
            s[nt][0] = v0 ? ex2_approx(sub_rn(s[nt][0], mn0)) : 0.0f;
            s[nt][1] = v1 ? ex2_approx(sub_rn(s[nt][1], mn0)) : 0.0f;
            s[nt][2] = v0 ? ex2_approx(sub_rn(s[nt][2], mn1)) : 0.0f;
            s[nt][3] = v1 ? ex2_approx(sub_rn(s[nt][3], mn1)) : 0.0f;
            rs0 = add_rn(rs0, add_rn(s[nt][0], s[nt][1]));
            rs1 = add_rn(rs1, add_rn(s[nt][2], s[nt][3]));
        }
        rs0 = qwe_lane4_sum(rs0);
        rs1 = qwe_lane4_sum(rs1);

        #pragma unroll
        for (int n = 0; n < 8; n++) {
            o[n][0] = mul_rn(o[n][0], a0);
            o[n][1] = mul_rn(o[n][1], a0);
            o[n][2] = mul_rn(o[n][2], a1);
            o[n][3] = mul_rn(o[n][3], a1);
        }

        cp_async_wait0();
        sync_warp();

        if (j0 + 16u < w_len) {
            u32 jn = j0 + 16u;
            #pragma unroll
            for (u32 rs = 0u; rs < 16u; rs += 2u) {
                u32 r   = rs + ld_r0;
                u32 rg  = w_start + ((jn + r < w_len) ? (jn + r) : (w_len - 1u));
                u32 swc = ld_c4 ^ ((r & 3u) << 1u);
                cp_async16(sk_base + (r * 64u + swc * 4u) * 4u,
                           gK + (((u64)rg * S_in + ho + ld_c4 * 4u) << 2u));
            }
            cp_async_commit();
        }

        #pragma unroll
        for (int kt = 0; kt < 2; kt++) {
            float p00 = shfl_idx_f32(s[kt][0], s_lo), p01 = shfl_idx_f32(s[kt][1], s_lo);
            float p10 = shfl_idx_f32(s[kt][2], s_lo), p11 = shfl_idx_f32(s[kt][3], s_lo);
            float p20 = shfl_idx_f32(s[kt][0], s_hi), p21 = shfl_idx_f32(s[kt][1], s_hi);
            float p30 = shfl_idx_f32(s[kt][2], s_hi), p31 = shfl_idx_f32(s[kt][3], s_hi);
            u32 pa0 = cvt_tf32(odd ? p01 : p00);
            u32 pa1 = cvt_tf32(odd ? p11 : p10);
            u32 pa2 = cvt_tf32(odd ? p21 : p20);
            u32 pa3 = cvt_tf32(odd ? p31 : p30);

            u32 vr0 = (u32)kt * 8u + tig;
            u32 vr1 = vr0 + 4u;
            #pragma unroll
            for (int n = 0; n < 8; n++) {
                u32 col = (((u32)n * 8u) ^ vswz) + gid;
                qwe_mma_tf32_acc(o[n][0], o[n][1], o[n][2], o[n][3],
                                 pa0, pa1, pa2, pa3,
                                 cvt_tf32(sV[vr0][col]), cvt_tf32(sV[vr1][col]));
            }
        }
        l0 = add_rn(mul_rn(l0, a0), rs0); m0 = mn0;
        l1 = add_rn(mul_rn(l1, a1), rs1); m1 = mn1;
    }

    /* Reuse sK[16][64] for coalesced epilogue / fused PK_Q8 quantize */
    sync_warp();
    float inv0 = div_rn(1.0f, l0);
    float inv1 = div_rn(1.0f, l1);
    #pragma unroll
    for (int n = 0; n < 8; n++) {
        u32 col = (u32)n * 8u + tig * 2u;
        sK[gid     ][col     ] = mul_rn(o[n][0], inv0);
        sK[gid     ][col + 1u] = mul_rn(o[n][1], inv0);
        sK[gid + 8u][col     ] = mul_rn(o[n][2], inv1);
        sK[gid + 8u][col + 1u] = mul_rn(o[n][3], inv1);
    }
    sync_warp();

    u32 lane8 = lane & 7u;
    u32 grp   = lane >> 3u;
    u32 dr    = grp >> 1u;   /* 0 or 1 */
    u32 blk   = grp & 1u;    /* 0 or 1 */
    u32 nb_d  = D >> 5u;
    u32 d_off = blk * 32u + lane8 * 4u;

    for (u32 r0 = 0u; r0 < 16u; r0 += 2u) {
        u32 rl = r0 + dr;
        bool valid = (i0 + rl) < w_len;
        u32 rg = w_start + i0 + rl;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (valid) {
            v0 = sK[rl][d_off + 0u];
            v1 = sK[rl][d_off + 1u];
            v2 = sK[rl][d_off + 2u];
            v3 = sK[rl][d_off + 3u];
        }
        if (Au) {
            u64 g_blk = (u64)rg * nb_d + (ho >> 5u) + blk;
            cu_quant8_group(v0, v1, v2, v3, lane8,
                            valid ? &Au[g_blk * 8u + lane8] : (u32 *)0,
                            valid ? &Ad[g_blk] : (float *)0,
                            valid);
        } else if (valid) {
            u64 base = (u64)rg * D + ho + d_off;
            Out[base + 0u] = v0; Out[base + 1u] = v1;
            Out[base + 2u] = v2; Out[base + 3u] = v3;
        }
    }
}
