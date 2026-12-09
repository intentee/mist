use std::num::NonZeroU32;
use std::num::NonZeroU64;

use mist_transformer_decoder_tensor_inventory::decoder_layout::DecoderLayout;
use mist_transformer_decoder_tensor_inventory::map_tensor_names::MapTensorNames;

use crate::arena_cursor::ArenaCursor;
use crate::constants::FIXED_REGION_ALIGNMENT;
use crate::cuda_attention_regions::CudaAttentionRegions;
use crate::cuda_cache_capacity::CudaCacheCapacity;
use crate::cuda_decoder_stack_regions::CudaDecoderStackRegions;
use crate::cuda_embedding_regions::CudaEmbeddingRegions;
use crate::cuda_hidden_state_readout::CudaHiddenStateReadout;
use crate::cuda_hidden_state_readout_regions::CudaHiddenStateReadoutRegions;
use crate::cuda_kv_page_pool::CudaKvPagePool;
use crate::cuda_layout_scope::CudaLayoutScope;
use crate::cuda_logit_readout::CudaLogitReadout;
use crate::cuda_logit_regions::CudaLogitRegions;
use crate::cuda_memory_layout_error::CudaMemoryLayoutError;
use crate::cuda_recurrent_state_fragment_map::CudaRecurrentStateFragmentMap;
use crate::cuda_rms_norm_regions::CudaRmsNormRegions;
use crate::cuda_step_capacity::CudaStepCapacity;
use crate::cuda_step_workspace_regions::CudaStepWorkspaceRegions;
use crate::cuda_token_granularity::CudaTokenGranularity;
use crate::finished_memory_layout::FinishedMemoryLayout;
use crate::kv_page_pool_placement::KvPagePoolPlacement;
use crate::layer_key_or_value_slice_of_every_kv_page::LayerKeyOrValueSliceOfEveryKvPage;
use crate::memory_layout_builder::MemoryLayoutBuilder;
use crate::unplaced_kv_page_pool::UnplacedKvPagePool;
use crate::unplaced_layer_key_or_value_slice_of_every_kv_page::UnplacedLayerKeyOrValueSliceOfEveryKvPage;
use crate::weight_upload::WeightUpload;

#[derive(Clone, Debug, PartialEq)]
pub struct CudaMemoryLayout<
    TLayerKeyOrValueSliceOfEveryKvPage = LayerKeyOrValueSliceOfEveryKvPage,
    TKvPagePool = CudaKvPagePool,
> {
    pub embedding: CudaEmbeddingRegions,
    pub attention: CudaAttentionRegions,
    pub layers: CudaDecoderStackRegions<TLayerKeyOrValueSliceOfEveryKvPage>,
    pub final_norm: CudaRmsNormRegions,
    pub logit_regions: CudaLogitRegions,
    pub hidden_state_readout: CudaHiddenStateReadoutRegions,
    pub weight_uploads: Vec<WeightUpload>,
    pub workspace: CudaStepWorkspaceRegions,
    pub weights_and_workspace_bytes: u64,
    pub kv_page_pool: TKvPagePool,
    pub recurrent_state_fragment_map: CudaRecurrentStateFragmentMap,
    pub end_device_pointer: u64,
}

impl CudaMemoryLayout<UnplacedLayerKeyOrValueSliceOfEveryKvPage, UnplacedKvPagePool> {
    /// # Errors
    ///
    /// Returns the [`CudaMemoryLayoutError`] of a decoder whose widths disagree with its heads, whose regions overflow, or whose recurrent state does not fit its KV pages.
    pub fn of_weights_and_workspace(
        decoder_layout: &DecoderLayout,
        step_capacity: CudaStepCapacity,
        token_granularity: CudaTokenGranularity,
        logit_readout: CudaLogitReadout,
        hidden_state_readout: &CudaHiddenStateReadout,
        scope: CudaLayoutScope,
        base_device_pointer: u64,
    ) -> Result<Self, CudaMemoryLayoutError> {
        let mut builder = MemoryLayoutBuilder::starting_at(base_device_pointer, token_granularity);
        let DecoderLayout {
            embedding,
            attention,
            layers,
            final_norm,
            lm_head,
        } = decoder_layout;
        let embedding_regions = builder.embedding_regions(embedding, scope);
        let attention_regions = builder.attention_regions(attention);
        let decoder_stack_regions = builder.decoder_stack_regions(
            layers,
            &attention_regions,
            embedding.width,
            step_capacity.token_budget.get(),
        );
        let final_norm_regions = builder.rms_norm_regions(final_norm, embedding.width);
        let logit_regions = builder.logit_regions(
            logit_readout,
            lm_head,
            &embedding_regions,
            step_capacity.batch_row_capacity,
        );
        let hidden_state_readout_regions = builder.hidden_state_readout_regions(
            hidden_state_readout,
            embedding.width,
            step_capacity.batch_row_capacity,
        );
        let workspace = builder.workspace_regions(
            decoder_layout,
            attention_regions.widths,
            attention_regions.layout.heads,
            step_capacity,
        );

        builder.finish(scope).map(
            |FinishedMemoryLayout {
                 weight_uploads,
                 fixed_end_device_pointer,
                 kv_page_pool,
                 recurrent_state_fragment_map,
             }| Self {
                embedding: embedding_regions,
                attention: attention_regions,
                layers: decoder_stack_regions,
                final_norm: final_norm_regions,
                logit_regions,
                hidden_state_readout: hidden_state_readout_regions,
                weight_uploads,
                workspace,
                weights_and_workspace_bytes: fixed_end_device_pointer
                    .saturating_sub(base_device_pointer),
                kv_page_pool,
                recurrent_state_fragment_map,
                end_device_pointer: fixed_end_device_pointer,
            },
        )
    }

    /// # Errors
    ///
    /// Returns the [`CudaMemoryLayoutError`] of a KV page pool whose regions overflow.
    pub fn place_kv_page_pool(
        self,
        CudaCacheCapacity { kv_pages }: CudaCacheCapacity,
    ) -> Result<CudaMemoryLayout, CudaMemoryLayoutError> {
        let Self {
            embedding,
            attention,
            layers,
            final_norm,
            logit_regions,
            hidden_state_readout,
            weight_uploads,
            workspace,
            weights_and_workspace_bytes,
            kv_page_pool:
                UnplacedKvPagePool {
                    bytes_per_kv_page,
                    tokens_per_kv_page,
                },
            recurrent_state_fragment_map,
            end_device_pointer,
        } = self;
        let mut cursor = ArenaCursor::starting_at(end_device_pointer);
        let elements_per_kv_page = u64::try_from(attention.kv_cache_element.element_byte_count())
            .ok()
            .and_then(|element_byte_count| bytes_per_kv_page.get().checked_div(element_byte_count))
            .and_then(NonZeroU64::new)
            .ok_or(CudaMemoryLayoutError::ArenaByteCountOverflow)
            .and_then(|kv_page_element_count| {
                NonZeroU32::try_from(kv_page_element_count)
                    .map_err(CudaMemoryLayoutError::ElementsPerKvPageExceedsU32)
            });

        usize::try_from(bytes_per_kv_page.get())
            .map_err(CudaMemoryLayoutError::BytesPerKvPageExceedsUsize)
            .and_then(|pool_bytes_per_kv_page| {
                let pool = cursor.region_of_elements(
                    &[kv_pages.get()],
                    pool_bytes_per_kv_page,
                    FIXED_REGION_ALIGNMENT,
                );

                elements_per_kv_page.and_then(|elements_per_kv_page| {
                    cursor.end_device_pointer().and_then(|end_device_pointer| {
                        KvPagePoolPlacement { pool }
                            .decoder_stack_regions(layers)
                            .map(|layers| CudaMemoryLayout {
                                embedding,
                                attention,
                                layers,
                                final_norm,
                                logit_regions,
                                hidden_state_readout,
                                weight_uploads,
                                workspace,
                                weights_and_workspace_bytes,
                                kv_page_pool: CudaKvPagePool {
                                    region: pool,
                                    bytes_per_kv_page,
                                    kv_page_count: kv_pages,
                                    elements_per_kv_page,
                                    tokens_per_kv_page,
                                },
                                recurrent_state_fragment_map,
                                end_device_pointer,
                            })
                    })
                })
            })
    }
}

impl CudaMemoryLayout {
    /// # Errors
    ///
    /// Returns the [`CudaMemoryLayoutError`] of a decoder whose widths disagree with its heads, or whose regions overflow.
    pub fn new(
        decoder_layout: &DecoderLayout,
        step_capacity: CudaStepCapacity,
        token_granularity: CudaTokenGranularity,
        logit_readout: CudaLogitReadout,
        hidden_state_readout: &CudaHiddenStateReadout,
        cache_capacity: CudaCacheCapacity,
        base_device_pointer: u64,
    ) -> Result<Self, CudaMemoryLayoutError> {
        CudaMemoryLayout::of_weights_and_workspace(
            decoder_layout,
            step_capacity,
            token_granularity,
            logit_readout,
            hidden_state_readout,
            CudaLayoutScope::WholeModel,
            base_device_pointer,
        )
        .and_then(|fixed_layout| fixed_layout.place_kv_page_pool(cache_capacity))
    }
}

impl<TLayerKeyOrValueSliceOfEveryKvPage, TKvPagePool> MapTensorNames
    for CudaMemoryLayout<TLayerKeyOrValueSliceOfEveryKvPage, TKvPagePool>
{
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        Ok(self)
            .and_then(|value| {
                value
                    .embedding
                    .with_mapped_tensor_names(map)
                    .map(|embedding| Self { embedding, ..value })
            })
            .and_then(|value| {
                value
                    .layers
                    .with_mapped_tensor_names(map)
                    .map(|layers| Self { layers, ..value })
            })
            .and_then(|value| {
                value
                    .final_norm
                    .with_mapped_tensor_names(map)
                    .map(|final_norm| Self {
                        final_norm,
                        ..value
                    })
            })
            .and_then(|value| {
                value
                    .weight_uploads
                    .with_mapped_tensor_names(map)
                    .map(|weight_uploads| Self {
                        weight_uploads,
                        ..value
                    })
            })
    }
}
