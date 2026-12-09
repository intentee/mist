use mist_transformer_decoder_tensor_inventory::shared_delta_net_layout::SharedDeltaNetLayout;

use crate::cuda_delta_net_workspace_regions::CudaDeltaNetWorkspaceRegions;
use crate::delta_net_widths::DeltaNetWidths;

#[derive(Clone, Debug, PartialEq)]
pub struct CudaDeltaNetRegions {
    pub layout: SharedDeltaNetLayout,
    pub widths: DeltaNetWidths,
    pub query_scale: f64,
    pub workspace: CudaDeltaNetWorkspaceRegions,
}
