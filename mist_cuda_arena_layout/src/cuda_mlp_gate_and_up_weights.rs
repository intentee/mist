use std::num::NonZeroU32;

use crate::cuda_mlp_fused_gate_and_up_weights::CudaMlpFusedGateAndUpWeights;
use crate::cuda_mlp_separate_gate_and_up_weights::CudaMlpSeparateGateAndUpWeights;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CudaMlpGateAndUpWeights {
    Fused {
        weights: CudaMlpFusedGateAndUpWeights,
        output_column_count: NonZeroU32,
    },
    Separate(Box<CudaMlpSeparateGateAndUpWeights>),
}
