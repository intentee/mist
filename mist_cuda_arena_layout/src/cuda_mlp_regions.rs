use mist_transformer_decoder_tensor_inventory::map_tensor_names::MapTensorNames;

use crate::cuda_mixture_of_experts_regions::CudaMixtureOfExpertsRegions;
use crate::cuda_swiglu_mlp_regions::CudaSwigluMlpRegions;

#[derive(Clone, Debug, PartialEq)]
pub enum CudaMlpRegions {
    MixtureOfExperts(Box<CudaMixtureOfExpertsRegions>),
    Swiglu(Box<CudaSwigluMlpRegions>),
}

impl MapTensorNames for CudaMlpRegions {
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        match self {
            Self::MixtureOfExperts(mixture_of_experts) => {
                Ok(Self::MixtureOfExperts(mixture_of_experts))
            }
            Self::Swiglu(swiglu) => swiglu.with_mapped_tensor_names(map).map(Self::Swiglu),
        }
    }
}
