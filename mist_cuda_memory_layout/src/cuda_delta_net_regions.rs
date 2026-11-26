use mist_decoder_layout::delta_net_layout::DeltaNetLayout;

use crate::cuda_delta_net_workspace_regions::CudaDeltaNetWorkspaceRegions;

#[derive(Clone, Debug, PartialEq)]
pub struct CudaDeltaNetRegions {
    pub layout: DeltaNetLayout,
    pub query_scale: f64,
    pub workspace: CudaDeltaNetWorkspaceRegions,
}
