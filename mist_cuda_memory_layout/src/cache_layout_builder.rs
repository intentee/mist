use mist_decoder_layout::attention_heads_layout::AttentionHeadsLayout;
use mist_decoder_layout::convolution_kernel_layout::ConvolutionKernelLayout;
use mist_decoder_layout::delta_rule_heads_layout::DeltaRuleHeadsLayout;
use mist_decoder_layout::gated_delta_net_layout::GatedDeltaNetLayout;

use crate::arena_cursor::ArenaCursor;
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
        }: CudaLayerRegions<(), ()>,
        heads: &AttentionHeadsLayout,
    ) -> CudaLayerRegions {
        CudaLayerRegions {
            input_norm,
            token_mixer: match token_mixer {
                CudaTokenMixerRegions::FullAttention {
                    layout,
                    query,
                    weights,
                    cache: (),
                } => CudaTokenMixerRegions::FullAttention {
                    layout,
                    query,
                    weights,
                    cache: self.key_value_regions(heads),
                },
                CudaTokenMixerRegions::GatedDeltaNet {
                    layout,
                    weights,
                    cache: (),
                } => CudaTokenMixerRegions::GatedDeltaNet {
                    cache: self.recurrent_state_regions(&layout),
                    layout,
                    weights,
                },
                CudaTokenMixerRegions::GatedFullAttention {
                    layout,
                    query_and_gate,
                    weights,
                    cache: (),
                } => CudaTokenMixerRegions::GatedFullAttention {
                    layout,
                    query_and_gate,
                    weights,
                    cache: self.key_value_regions(heads),
                },
            },
            post_attention_norm,
            mlp,
        }
    }

    fn key_value_regions(
        &mut self,
        AttentionHeadsLayout {
            key_value_head_count,
            head_dimension,
            ..
        }: &AttentionHeadsLayout,
    ) -> CudaKeyValueRegions {
        let unit = [
            self.cache_capacity.tokens_per_kv_page.get(),
            key_value_head_count.get(),
            head_dimension.get(),
        ];

        CudaKeyValueRegions {
            keys: self.cache_cursor.array_of_units(
                self.cache_capacity.kv_page_count,
                &unit,
                size_of::<u16>(),
            ),
            values: self.cache_cursor.array_of_units(
                self.cache_capacity.kv_page_count,
                &unit,
                size_of::<u16>(),
            ),
        }
    }

    fn recurrent_state_regions(
        &mut self,
        GatedDeltaNetLayout {
            convolution_kernel: ConvolutionKernelLayout { kernel_size, .. },
            heads:
                DeltaRuleHeadsLayout {
                    query_key_head_count,
                    query_key_head_dimension,
                    value_head_count,
                    value_head_dimension,
                },
            ..
        }: &GatedDeltaNetLayout,
    ) -> CudaRecurrentStateRegions {
        let history = kernel_size.get().saturating_sub(1);
        let state_slot_count = self.cache_capacity.state_slot_count;
        let query_key_width = self.cache_cursor.checked_width(
            query_key_head_count
                .get()
                .checked_mul(query_key_head_dimension.get()),
        );
        let value_width = self.cache_cursor.checked_width(
            value_head_count
                .get()
                .checked_mul(value_head_dimension.get()),
        );

        CudaRecurrentStateRegions {
            query_convolution: self.cache_cursor.array_of_units(
                state_slot_count,
                &[history, query_key_width],
                size_of::<f32>(),
            ),
            key_convolution: self.cache_cursor.array_of_units(
                state_slot_count,
                &[history, query_key_width],
                size_of::<f32>(),
            ),
            value_convolution: self.cache_cursor.array_of_units(
                state_slot_count,
                &[history, value_width],
                size_of::<f32>(),
            ),
            delta_rule: self.cache_cursor.array_of_units(
                state_slot_count,
                &[
                    value_head_count.get(),
                    query_key_head_dimension.get(),
                    value_head_dimension.get(),
                ],
                size_of::<f32>(),
            ),
        }
    }
}
