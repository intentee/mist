use crate::arena_array::ArenaArray;
use crate::cuda_delta_net_regions::CudaDeltaNetRegions;
use crate::cuda_hybrid_token_mixer_regions::CudaHybridTokenMixerRegions;
use crate::cuda_layer_regions::CudaLayerRegions;

#[derive(Clone, Debug, PartialEq)]
pub struct CudaHybridStackRegions<TCacheArray = ArenaArray> {
    pub delta_net: Box<CudaDeltaNetRegions>,
    pub layers: Vec<CudaLayerRegions<CudaHybridTokenMixerRegions<TCacheArray>>>,
}
