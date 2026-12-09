use crate::cuda_fp8_e4m3_weight_rows::CudaFp8E4m3WeightRows;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CudaFp8E4m3ProjectionWeights<const PIECE_COUNT: usize> {
    pub pieces: [CudaFp8E4m3WeightRows; PIECE_COUNT],
}
