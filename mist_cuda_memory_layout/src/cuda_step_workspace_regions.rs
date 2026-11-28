use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::cuda_attention_workspace_regions::CudaAttentionWorkspaceRegions;
use crate::cuda_mixture_of_experts_workspace_regions::CudaMixtureOfExpertsWorkspaceRegions;
use crate::cuda_mlp_workspace_regions::CudaMlpWorkspaceRegions;
use crate::cuda_step_metadata_regions::CudaStepMetadataRegions;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CudaStepWorkspaceRegions {
    pub metadata: CudaStepMetadataRegions,
    pub kv_page_tables: CudaDeviceRegion,
    pub hidden: CudaDeviceRegion,
    pub residual: CudaDeviceRegion,
    pub normalized: CudaDeviceRegion,
    pub mixed: CudaDeviceRegion,
    pub final_hidden: CudaDeviceRegion,
    pub attention: CudaAttentionWorkspaceRegions,
    pub mlp: CudaMlpWorkspaceRegions,
    pub mixture_of_experts: CudaMixtureOfExpertsWorkspaceRegions,
    pub low_rank_rows: CudaDeviceRegion,
    pub readout_rows: CudaDeviceRegion,
}
