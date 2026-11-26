use mist_decoder_layout::swiglu_mlp_layout::SwigluMlpLayout;

use crate::cuda_mlp_weight_regions::CudaMlpWeightRegions;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CudaMlpRegions {
    pub layout: SwigluMlpLayout,
    pub weights: CudaMlpWeightRegions,
}
