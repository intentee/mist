use crate::cuda_delta_net_beta_and_decay_projections::CudaDeltaNetBetaAndDecayProjections;
use crate::cuda_fp8_e4m3_weight_rows::CudaFp8E4m3WeightRows;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CudaDeltaNetFp8E4m3InputProjections {
    pub query_key_value_and_output_gate: CudaFp8E4m3WeightRows,
    pub beta_and_decay: CudaDeltaNetBetaAndDecayProjections,
}
