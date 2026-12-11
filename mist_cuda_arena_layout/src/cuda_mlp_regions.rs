use crate::cuda_mixture_of_experts_regions::CudaMixtureOfExpertsRegions;
use crate::cuda_swiglu_mlp_regions::CudaSwigluMlpRegions;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CudaMlpRegions {
    MixtureOfExperts(Box<CudaMixtureOfExpertsRegions>),
    Swiglu(Box<CudaSwigluMlpRegions>),
}
