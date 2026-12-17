// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// f16 FullyConnected on Xe2 DPAS: C[M, N] = A[M, K] * W^T [+ bias[N]] [+ R[M, N]], f32 accumulation.
// DPAS A = rows of A (read_16b_32r16x2c: lane = k, component = row, two k halves), DPAS B = W with lane = n and 16 k as
// 8 VNNI dwords: W_KN 0 reads W [N, K] with read_transpose_32b_16r8x1c, W_KN 1 reads W [K, N] with
// read_transform_16b_32r16x1c. C (lane = n, component = row) is stored as is by write_16b_8r16x1c.
// Subgroup tile TM x TN, workgroup WGM x WGN subgroups, no SLM. 2D reads past row M return 0 and 2D writes past it are
// dropped, so the M tail needs no guard. Host contract (FullyConnectedDpasF16 validate_impl): K % 32 == 0, N % TN == 0,
// dense bfyx f16 tensors.
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_intel_subgroup_matrix_multiply_accumulate : enable
#pragma OPENCL EXTENSION cl_intel_subgroup_2d_block_io : enable

#if TM != 32 || TN % 16 != 0
#    error "fc_dpas_f16: TM must be 32 and TN a multiple of 16"
#endif

#define FC_MB (TM / 8)
#define FC_NB (TN / 16)

__attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(16, WGM * WGN, 1))) KERNEL(fc_dpas_f16)(
    const __global half* A,
    const __global half* W,
    const __global half* bias,
    const __global half* R,
    __global half* C,
    int M,
    int N,
    int K) {
    const int sg = get_local_id(1);
    const int m0 = (get_group_id(1) * WGM + sg / WGN) * TM;
    const int n0 = (get_group_id(0) * WGN + sg % WGN) * TN;
    if (m0 >= M || n0 >= N)  // subgroup-uniform; no barriers in this kernel
        return;

    const int a_bytes = K * 2;
    float8 acc[FC_MB][FC_NB];
    __attribute__((opencl_unroll_hint)) for (int i = 0; i < FC_MB; ++i)
        __attribute__((opencl_unroll_hint)) for (int j = 0; j < FC_NB; ++j) acc[i][j] = (float8)0.0f;

    for (int k = 0; k < K; k += 32) {
        ushort a_raw[2 * TM];  // [k half][row]
        uint b_raw[FC_NB][16];  // [n block][k half * 8 + VNNI dword]
        intel_sub_group_2d_block_read_16b_32r16x2c((__global void*)A, a_bytes, M, a_bytes, (int2)(k, m0), a_raw);
        __attribute__((opencl_unroll_hint)) for (int j = 0; j < FC_NB; ++j) {
#if W_KN
            intel_sub_group_2d_block_read_transform_16b_32r16x1c((__global void*)W, N * 2, K, N * 2, (int2)(n0 + 16 * j, k), b_raw[j]);
#else
            intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global void*)W, a_bytes, N, a_bytes, (int2)(k / 2, n0 + 16 * j), &b_raw[j][0]);
            intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global void*)W, a_bytes, N, a_bytes, (int2)(k / 2 + 8, n0 + 16 * j), &b_raw[j][8]);
#endif
        }
        __attribute__((opencl_unroll_hint)) for (int h = 0; h < 2; ++h) {
            __attribute__((opencl_unroll_hint)) for (int i = 0; i < FC_MB; ++i) {
                const ushort* ar = &a_raw[h * TM + 8 * i];
                const short8 a = (short8)(ar[0], ar[1], ar[2], ar[3], ar[4], ar[5], ar[6], ar[7]);
                __attribute__((opencl_unroll_hint)) for (int j = 0; j < FC_NB; ++j) {
                    const uint* br = &b_raw[j][8 * h];
                    const int8 b = (int8)(br[0], br[1], br[2], br[3], br[4], br[5], br[6], br[7]);
                    acc[i][j] = intel_sub_group_f16_f16_matrix_mad_k16(a, b, acc[i][j]);
                }
            }
        }
    }

    const int lane = get_sub_group_local_id();
    const int c_bytes = N * 2;
#if HAS_RES
    // All residual tiles are read before the first store: R may alias C (in-place sum), and reading them up front
    // keeps IGC from serialising one load / store round trip per tile.
    ushort r_all[FC_NB][FC_MB][8];
    __attribute__((opencl_unroll_hint)) for (int j = 0; j < FC_NB; ++j)
        __attribute__((opencl_unroll_hint)) for (int i = 0; i < FC_MB; ++i)
            intel_sub_group_2d_block_read_16b_8r16x1c((__global void*)R, c_bytes, M, c_bytes, (int2)(n0 + 16 * j, m0 + 8 * i), r_all[j][i]);
#endif
    __attribute__((opencl_unroll_hint)) for (int j = 0; j < FC_NB; ++j) {
#if HAS_BIAS
        const float bv = (float)bias[n0 + 16 * j + lane];
#endif
        __attribute__((opencl_unroll_hint)) for (int i = 0; i < FC_MB; ++i) {
            float8 v = acc[i][j];
#if HAS_BIAS
            v += bv;
#endif
#if HAS_RES
            const ushort* r = r_all[j][i];
            v += convert_float8(as_half8((ushort8)(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7])));
#endif
            const ushort8 o = as_ushort8(convert_half8(v));
            ushort o_raw[8] = {o.s0, o.s1, o.s2, o.s3, o.s4, o.s5, o.s6, o.s7};
            intel_sub_group_2d_block_write_16b_8r16x1c((__global void*)C, c_bytes, M, c_bytes, (int2)(n0 + 16 * j, m0 + 8 * i), o_raw);
        }
    }
}

#undef FC_MB
#undef FC_NB
