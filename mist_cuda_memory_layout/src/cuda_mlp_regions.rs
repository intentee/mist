use crate::cuda_mixture_of_experts_regions::CudaMixtureOfExpertsRegions;
use crate::cuda_swiglu_mlp_regions::CudaSwigluMlpRegions;

#[derive(Clone, Debug, PartialEq)]
pub enum CudaMlpRegions {
    MixtureOfExperts(CudaMixtureOfExpertsRegions),
    Swiglu(Box<CudaSwigluMlpRegions>),
}
