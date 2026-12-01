use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::cuda_decoder_stack_regions::CudaDecoderStackRegions;
use crate::cuda_full_attention_regions::CudaFullAttentionRegions;
use crate::cuda_hybrid_stack_regions::CudaHybridStackRegions;
use crate::cuda_hybrid_token_mixer_regions::CudaHybridTokenMixerRegions;
use crate::cuda_key_value_regions::CudaKeyValueRegions;
use crate::cuda_layer_regions::CudaLayerRegions;
use crate::cuda_memory_layout_error::CudaMemoryLayoutError;
use crate::layer_key_or_value_slice_of_every_kv_page::LayerKeyOrValueSliceOfEveryKvPage;
use crate::unplaced_layer_key_or_value_slice_of_every_kv_page::UnplacedLayerKeyOrValueSliceOfEveryKvPage;

pub struct KvPagePoolPlacement {
    pub pool: CudaDeviceRegion,
}

impl KvPagePoolPlacement {
    pub fn decoder_stack_regions(
        &self,
        layers: CudaDecoderStackRegions<UnplacedLayerKeyOrValueSliceOfEveryKvPage>,
    ) -> Result<CudaDecoderStackRegions, CudaMemoryLayoutError> {
        match layers {
            CudaDecoderStackRegions::FullAttention(layers) => layers
                .into_iter()
                .map(|layer| self.layer_regions(layer, Self::full_attention_regions))
                .collect::<Result<Vec<_>, CudaMemoryLayoutError>>()
                .map(CudaDecoderStackRegions::FullAttention),
            CudaDecoderStackRegions::Hybrid(CudaHybridStackRegions { delta_net, layers }) => layers
                .into_iter()
                .map(|layer| self.layer_regions(layer, Self::hybrid_token_mixer_regions))
                .collect::<Result<Vec<_>, CudaMemoryLayoutError>>()
                .map(|layers| {
                    CudaDecoderStackRegions::Hybrid(CudaHybridStackRegions { delta_net, layers })
                }),
        }
    }

    fn full_attention_regions(
        &self,
        CudaFullAttentionRegions {
            layout,
            input_projections,
            weights,
            cache,
        }: CudaFullAttentionRegions<UnplacedLayerKeyOrValueSliceOfEveryKvPage>,
    ) -> Result<CudaFullAttentionRegions, CudaMemoryLayoutError> {
        self.key_value_regions(cache)
            .map(|cache| CudaFullAttentionRegions {
                layout,
                input_projections,
                weights,
                cache,
            })
    }

    fn hybrid_token_mixer_regions(
        &self,
        token_mixer: CudaHybridTokenMixerRegions<UnplacedLayerKeyOrValueSliceOfEveryKvPage>,
    ) -> Result<CudaHybridTokenMixerRegions, CudaMemoryLayoutError> {
        match token_mixer {
            CudaHybridTokenMixerRegions::GatedDeltaNet {
                layout,
                weights,
                state_fragments,
            } => Ok(CudaHybridTokenMixerRegions::GatedDeltaNet {
                layout,
                weights,
                state_fragments,
            }),
            CudaHybridTokenMixerRegions::GatedFullAttention {
                layout,
                input_projections,
                weights,
                cache,
            } => self.key_value_regions(cache).map(|cache| {
                CudaHybridTokenMixerRegions::GatedFullAttention {
                    layout,
                    input_projections,
                    weights,
                    cache,
                }
            }),
        }
    }

    fn key_value_regions(
        &self,
        CudaKeyValueRegions {
            keys,
            values,
            scales,
        }: CudaKeyValueRegions<UnplacedLayerKeyOrValueSliceOfEveryKvPage>,
    ) -> Result<CudaKeyValueRegions, CudaMemoryLayoutError> {
        self.layer_key_or_value_slice_of_every_kv_page(keys)
            .and_then(|keys| {
                self.layer_key_or_value_slice_of_every_kv_page(values)
                    .map(|values| CudaKeyValueRegions {
                        keys,
                        values,
                        scales,
                    })
            })
    }

    fn layer_key_or_value_slice_of_every_kv_page(
        &self,
        UnplacedLayerKeyOrValueSliceOfEveryKvPage {
            slice_byte_count,
            byte_offset_in_kv_page,
        }: UnplacedLayerKeyOrValueSliceOfEveryKvPage,
    ) -> Result<LayerKeyOrValueSliceOfEveryKvPage, CudaMemoryLayoutError> {
        usize::try_from(byte_offset_in_kv_page)
            .ok()
            .and_then(|byte_offset| {
                self.pool
                    .byte_count
                    .checked_sub(byte_offset)
                    .map(|byte_count| self.pool.sub_region(byte_offset, byte_count))
            })
            .ok_or(CudaMemoryLayoutError::ArenaByteCountOverflow)
            .and_then(|pool_starting_at_slice_of_page_zero| {
                pool_starting_at_slice_of_page_zero
                    .map_err(CudaMemoryLayoutError::LayerKeyOrValueSliceOfEveryKvPageNotCarved)
            })
            .map(
                |pool_starting_at_slice_of_page_zero| LayerKeyOrValueSliceOfEveryKvPage {
                    pool_starting_at_slice_of_page_zero,
                    slice_byte_count,
                },
            )
    }

    fn layer_regions<TUnplacedTokenMixer, TTokenMixer>(
        &self,
        CudaLayerRegions {
            input_norm,
            token_mixer,
            post_attention_norm,
            mlp,
        }: CudaLayerRegions<TUnplacedTokenMixer>,
        token_mixer_regions: fn(
            &Self,
            TUnplacedTokenMixer,
        ) -> Result<TTokenMixer, CudaMemoryLayoutError>,
    ) -> Result<CudaLayerRegions<TTokenMixer>, CudaMemoryLayoutError> {
        token_mixer_regions(self, token_mixer).map(|token_mixer| CudaLayerRegions {
            input_norm,
            token_mixer,
            post_attention_norm,
            mlp,
        })
    }
}
