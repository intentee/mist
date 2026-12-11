use crate::cuda_bf16_projection_weights::CudaBf16ProjectionWeights;
use crate::cuda_fp8_e4m3_projection_weights::CudaFp8E4m3ProjectionWeights;
use crate::cuda_nvfp4_projection_weights::CudaNvfp4ProjectionWeights;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CudaProjectionWeights<const PIECE_COUNT: usize> {
    Bf16(CudaBf16ProjectionWeights<PIECE_COUNT>),
    Fp8E4m3(CudaFp8E4m3ProjectionWeights<PIECE_COUNT>),
    Nvfp4(CudaNvfp4ProjectionWeights<PIECE_COUNT>),
}
