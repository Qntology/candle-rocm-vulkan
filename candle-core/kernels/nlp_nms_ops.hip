// NLP-NMS kernels for ROCm / HIP (`kernels/nlp_nms_ops_impl.h`).
#include "nlp_nms_ops_impl.h"

NLP_NMS_INSTANTIATE_TYPED(f32, float)
NLP_NMS_INSTANTIATE_TYPED(f16, ax_f16)
NLP_NMS_INSTANTIATE_TYPED(bf16, ax_bf16)
NLP_NMS_INSTANTIATE_COMMON
