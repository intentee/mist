use mist_decoder_layout::delta_net_layout::DeltaNetLayout;

use crate::cuda_delta_net_workspace_regions::CudaDeltaNetWorkspaceRegions;
use crate::delta_net_widths::DeltaNetWidths;

#[derive(Clone, Debug, PartialEq)]
pub struct CudaDeltaNetRegions {
    pub layout: DeltaNetLayout,
    pub widths: DeltaNetWidths,
    pub query_scale: f64,
    pub workspace: CudaDeltaNetWorkspaceRegions,
}
