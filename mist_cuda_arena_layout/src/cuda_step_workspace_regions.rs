use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::cuda_attention_workspace_regions::CudaAttentionWorkspaceRegions;
use crate::cuda_fp8_e4m3_input_regions::CudaFp8E4m3InputRegions;
use crate::cuda_mixture_of_experts_workspace_regions::CudaMixtureOfExpertsWorkspaceRegions;
use crate::cuda_mlp_intermediate_regions::CudaMlpIntermediateRegions;
use crate::cuda_nvfp4_input_regions::CudaNvfp4InputRegions;
use crate::cuda_step_metadata_regions::CudaStepMetadataRegions;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CudaStepWorkspaceRegions {
    pub metadata: CudaStepMetadataRegions,
    pub kv_page_tables: CudaDeviceRegion,
    pub recurrent_state_fragment_addresses: CudaDeviceRegion,
    pub hidden: CudaDeviceRegion,
    pub residual: CudaDeviceRegion,
    pub normalized: CudaDeviceRegion,
    pub mixed: CudaDeviceRegion,
    pub final_hidden: CudaDeviceRegion,
    pub attention: CudaAttentionWorkspaceRegions,
    pub mlp_intermediates: CudaMlpIntermediateRegions,
    pub mixture_of_experts: CudaMixtureOfExpertsWorkspaceRegions,
    pub low_rank_rows: CudaDeviceRegion,
    pub fp8_e4m3_inputs: CudaFp8E4m3InputRegions,
    pub nvfp4_inputs: CudaNvfp4InputRegions,
    pub readout_rows: CudaDeviceRegion,
}
