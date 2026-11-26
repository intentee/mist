use crate::arena_array::ArenaArray;
use crate::arena_cursor::ArenaCursor;
use crate::arena_unit::ArenaUnit;
use crate::cuda_cache_capacity::CudaCacheCapacity;
use crate::cuda_key_value_regions::CudaKeyValueRegions;
use crate::cuda_layer_regions::CudaLayerRegions;
use crate::cuda_memory_layout_error::CudaMemoryLayoutError;
use crate::cuda_recurrent_state_regions::CudaRecurrentStateRegions;
use crate::cuda_token_mixer_regions::CudaTokenMixerRegions;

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

    pub fn end_device_pointer(self) -> Result<u64, CudaMemoryLayoutError> {
        self.cache_cursor.end_device_pointer()
    }

    pub fn layer_regions(
        &mut self,
        CudaLayerRegions {
            input_norm,
            token_mixer,
            post_attention_norm,
            mlp,
        }: CudaLayerRegions<ArenaUnit>,
    ) -> CudaLayerRegions {
        CudaLayerRegions {
            input_norm,
            token_mixer: match token_mixer {
                CudaTokenMixerRegions::FullAttention {
                    layout,
                    query,
                    weights,
                    cache,
                } => CudaTokenMixerRegions::FullAttention {
                    layout,
                    query,
                    weights,
                    cache: self.key_value_regions(cache),
                },
                CudaTokenMixerRegions::GatedDeltaNet {
                    layout,
                    weights,
                    cache,
                } => CudaTokenMixerRegions::GatedDeltaNet {
                    layout,
                    weights,
                    cache: self.recurrent_state_regions(cache),
                },
                CudaTokenMixerRegions::GatedFullAttention {
                    layout,
                    query_and_gate,
                    weights,
                    cache,
                } => CudaTokenMixerRegions::GatedFullAttention {
                    layout,
                    query_and_gate,
                    weights,
                    cache: self.key_value_regions(cache),
                },
            },
            post_attention_norm,
            mlp,
        }
    }

    fn key_value_regions(
        &mut self,
        CudaKeyValueRegions { keys, values }: CudaKeyValueRegions<ArenaUnit>,
    ) -> CudaKeyValueRegions {
        CudaKeyValueRegions {
            keys: self.kv_page_array(keys),
            values: self.kv_page_array(values),
        }
    }

    fn kv_page_array(&mut self, unit: ArenaUnit) -> ArenaArray {
        self.cache_cursor
            .array_of_units(self.cache_capacity.kv_page_count, unit)
    }

    fn recurrent_state_regions(
        &mut self,
        CudaRecurrentStateRegions {
            query_convolution,
            key_convolution,
            value_convolution,
            delta_rule,
        }: CudaRecurrentStateRegions<ArenaUnit>,
    ) -> CudaRecurrentStateRegions {
        CudaRecurrentStateRegions {
            query_convolution: self.state_slot_array(query_convolution),
            key_convolution: self.state_slot_array(key_convolution),
            value_convolution: self.state_slot_array(value_convolution),
            delta_rule: self.state_slot_array(delta_rule),
        }
    }

    fn state_slot_array(&mut self, unit: ArenaUnit) -> ArenaArray {
        self.cache_cursor
            .array_of_units(self.cache_capacity.state_slot_count, unit)
    }
}
