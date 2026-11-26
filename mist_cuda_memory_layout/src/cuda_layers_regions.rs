use crate::arena_array::ArenaArray;
use crate::cuda_full_attention_regions::CudaFullAttentionRegions;
use crate::cuda_hybrid_layers_regions::CudaHybridLayersRegions;
use crate::cuda_layer_regions::CudaLayerRegions;

#[derive(Clone, Debug, PartialEq)]
pub enum CudaLayersRegions<TCacheArray = ArenaArray> {
    FullAttention(Vec<CudaLayerRegions<CudaFullAttentionRegions<TCacheArray>>>),
    Hybrid(CudaHybridLayersRegions<TCacheArray>),
}
