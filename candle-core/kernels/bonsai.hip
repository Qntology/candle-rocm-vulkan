// ROCm HIP instantiations of Ternary Bonsai (`Q2_0_G128`) and signed Block-128 FWHT kernels.
#include "bonsai_impl.h"

BONSAI_FWHT128_KERNEL(bonsai_fwht128_signed_f32)
BONSAI_Q2_MATMUL_KERNEL(bonsai_q2_0_g128_matmul_f32)
BONSAI_Q2_DEQUANT_KERNEL(bonsai_q2_0_g128_dequant_f32)
