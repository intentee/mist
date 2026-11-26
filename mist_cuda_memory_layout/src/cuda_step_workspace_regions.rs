use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::cuda_attention_workspace_regions::CudaAttentionWorkspaceRegions;
use crate::cuda_delta_net_workspace_regions::CudaDeltaNetWorkspaceRegions;
use crate::cuda_mlp_workspace_regions::CudaMlpWorkspaceRegions;
use crate::cuda_step_metadata_regions::CudaStepMetadataRegions;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CudaStepWorkspaceRegions {
    pub metadata: CudaStepMetadataRegions,
    pub hidden: CudaDeviceRegion,
    pub residual: CudaDeviceRegion,
    pub normalized: CudaDeviceRegion,
    pub mixed: CudaDeviceRegion,
    pub final_hidden: CudaDeviceRegion,
    pub attention: CudaAttentionWorkspaceRegions,
    pub delta_net: CudaDeltaNetWorkspaceRegions,
    pub mlp: CudaMlpWorkspaceRegions,
    pub low_rank_rows: CudaDeviceRegion,
    pub readout_rows: CudaDeviceRegion,
    pub logits: CudaDeviceRegion,
}
