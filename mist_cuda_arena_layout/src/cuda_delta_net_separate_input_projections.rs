use crate::cuda_delta_net_beta_and_decay_projections::CudaDeltaNetBetaAndDecayProjections;
use crate::cuda_projection_weights::CudaProjectionWeights;
use crate::projection_input_quantization::ProjectionInputQuantization;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CudaDeltaNetSeparateInputProjections {
    pub projection_input_quantization: ProjectionInputQuantization,
    pub query_key_value: CudaProjectionWeights<1>,
    pub output_gate: CudaProjectionWeights<1>,
    pub beta_and_decay: CudaDeltaNetBetaAndDecayProjections,
}
