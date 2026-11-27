use crate::arena_array::ArenaArray;
use crate::arena_cursor::ArenaCursor;
use crate::cuda_cache_capacity::CudaCacheCapacity;
use crate::cuda_decoder_stack_regions::CudaDecoderStackRegions;
use crate::cuda_full_attention_regions::CudaFullAttentionRegions;
use crate::cuda_hybrid_stack_regions::CudaHybridStackRegions;
use crate::cuda_hybrid_token_mixer_regions::CudaHybridTokenMixerRegions;
use crate::cuda_key_value_regions::CudaKeyValueRegions;
use crate::cuda_layer_regions::CudaLayerRegions;
use crate::cuda_memory_layout_error::CudaMemoryLayoutError;
use crate::cuda_recurrent_state_regions::CudaRecurrentStateRegions;
use crate::unplaced_arena_array::UnplacedArenaArray;

pub struct CacheLayoutBuilder {
    cache_cursor: ArenaCursor,
    cache_capacity: CudaCacheCapacity,
}

impl CacheLayoutBuilder {
    pub const fn starting_at(
        cache_start_device_pointer: u64,
        cache_capacity: CudaCacheCapacity,
    ) -> Self {
        Self {
            cache_cursor: ArenaCursor::starting_at(cache_start_device_pointer),
            cache_capacity,
        }
    }

    pub fn decoder_stack_regions(
        &mut self,
        layers: CudaDecoderStackRegions<UnplacedArenaArray>,
    ) -> CudaDecoderStackRegions {
        match layers {
            CudaDecoderStackRegions::FullAttention(layers) => {
                CudaDecoderStackRegions::FullAttention(
                    layers
                        .into_iter()
                        .map(|layer| self.layer_regions(layer, Self::full_attention_regions))
                        .collect(),
                )
            }
            CudaDecoderStackRegions::Hybrid(CudaHybridStackRegions { delta_net, layers }) => {
                CudaDecoderStackRegions::Hybrid(CudaHybridStackRegions {
                    delta_net,
                    layers: layers
                        .into_iter()
                        .map(|layer| self.layer_regions(layer, Self::hybrid_token_mixer_regions))
                        .collect(),
                })
            }
        }
    }

    pub fn end_device_pointer(self) -> Result<u64, CudaMemoryLayoutError> {
        self.cache_cursor.end_device_pointer()
    }

    fn full_attention_regions(
        &mut self,
        CudaFullAttentionRegions {
            layout,
            query,
            weights,
            cache,
        }: CudaFullAttentionRegions<UnplacedArenaArray>,
    ) -> CudaFullAttentionRegions {
        CudaFullAttentionRegions {
            layout,
            query,
            weights,
            cache: self.key_value_regions(cache),
        }
    }

    fn hybrid_token_mixer_regions(
        &mut self,
        token_mixer: CudaHybridTokenMixerRegions<UnplacedArenaArray>,
    ) -> CudaHybridTokenMixerRegions {
        match token_mixer {
            CudaHybridTokenMixerRegions::GatedDeltaNet {
                layout,
                weights,
                cache,
            } => CudaHybridTokenMixerRegions::GatedDeltaNet {
                layout,
                weights,
                cache: self.recurrent_state_regions(cache),
            },
            CudaHybridTokenMixerRegions::GatedFullAttention {
                layout,
                query_and_gate,
                weights,
                cache,
            } => CudaHybridTokenMixerRegions::GatedFullAttention {
                layout,
                query_and_gate,
                weights,
                cache: self.key_value_regions(cache),
            },
        }
    }

    fn key_value_regions(
        &mut self,
        CudaKeyValueRegions { keys, values }: CudaKeyValueRegions<UnplacedArenaArray>,
    ) -> CudaKeyValueRegions {
        CudaKeyValueRegions {
            keys: self.kv_page_array(keys),
            values: self.kv_page_array(values),
        }
    }

    fn kv_page_array(&mut self, unit: UnplacedArenaArray) -> ArenaArray {
        self.cache_cursor
            .placed_array(self.cache_capacity.kv_pages.get(), unit)
    }

    fn layer_regions<TUnits, TArrays>(
        &mut self,
        CudaLayerRegions {
            input_norm,
            token_mixer,
            post_attention_norm,
            mlp,
        }: CudaLayerRegions<TUnits>,
        token_mixer_regions: fn(&mut Self, TUnits) -> TArrays,
    ) -> CudaLayerRegions<TArrays> {
        CudaLayerRegions {
            input_norm,
            token_mixer: token_mixer_regions(self, token_mixer),
            post_attention_norm,
            mlp,
        }
    }

    fn recurrent_state_regions(
        &mut self,
        CudaRecurrentStateRegions {
            query_convolution,
            key_convolution,
            value_convolution,
            delta_rule,
        }: CudaRecurrentStateRegions<UnplacedArenaArray>,
    ) -> CudaRecurrentStateRegions {
        CudaRecurrentStateRegions {
            query_convolution: self.state_slot_array(query_convolution),
            key_convolution: self.state_slot_array(key_convolution),
            value_convolution: self.state_slot_array(value_convolution),
            delta_rule: self.state_slot_array(delta_rule),
        }
    }

    fn state_slot_array(&mut self, unit: UnplacedArenaArray) -> ArenaArray {
        self.cache_cursor
            .placed_array(self.cache_capacity.state_slots.get(), unit)
    }
}
