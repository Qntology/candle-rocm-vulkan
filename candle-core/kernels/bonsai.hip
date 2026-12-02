// ROCm HIP instantiations of Ternary Bonsai (`Q2_0_G128`) and signed Block-128 FWHT kernels.
#include "bonsai_impl.h"

BONSAI_FWHT128_KERNEL(bonsai_fwht128_signed_f32)
BONSAI_Q2_MATMUL_KERNEL(bonsai_q2_0_g128_matmul_f32)
BONSAI_Q2_TILE16_KERNEL(bonsai_q2_0_g128_tile16_f32)
BONSAI_Q2_GATE_UP_SILU_KERNEL(bonsai_q2_0_g128_gus1_f32, 1)
BONSAI_Q2_GATE_UP_SILU_KERNEL(bonsai_q2_0_g128_gus8_f32, 8)
BONSAI_Q2_DEQUANT_KERNEL(bonsai_q2_0_g128_dequant_f32)
BONSAI_Q2_DEQUANT_ROWS_16_KERNEL(bonsai_q2_0_g128_dq_rows_bf16, b_f2bf)
BONSAI_Q2_DEQUANT_ROWS_16_KERNEL(bonsai_q2_0_g128_dq_rows_f16, b_f2h)
