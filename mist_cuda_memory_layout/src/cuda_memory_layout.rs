use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_decoder_layout::decoder_layout::DecoderLayout;

use crate::arena_array::ArenaArray;
use crate::cache_layout_builder::CacheLayoutBuilder;
use crate::cuda_attention_regions::CudaAttentionRegions;
use crate::cuda_cache_capacity::CudaCacheCapacity;
use crate::cuda_decoder_stack_regions::CudaDecoderStackRegions;
use crate::cuda_embedding_regions::CudaEmbeddingRegions;
use crate::cuda_full_attention_regions::CudaFullAttentionRegions;
use crate::cuda_hidden_state_readout::CudaHiddenStateReadout;
use crate::cuda_hidden_state_readout_regions::CudaHiddenStateReadoutRegions;
use crate::cuda_hybrid_stack_regions::CudaHybridStackRegions;
use crate::cuda_hybrid_token_mixer_regions::CudaHybridTokenMixerRegions;
use crate::cuda_key_value_regions::CudaKeyValueRegions;
use crate::cuda_layer_regions::CudaLayerRegions;
use crate::cuda_logit_readout::CudaLogitReadout;
use crate::cuda_logit_regions::CudaLogitRegions;
use crate::cuda_memory_layout_error::CudaMemoryLayoutError;
use crate::cuda_recurrent_state_regions::CudaRecurrentStateRegions;
use crate::cuda_rms_norm_regions::CudaRmsNormRegions;
use crate::cuda_step_capacity::CudaStepCapacity;
use crate::cuda_step_workspace_regions::CudaStepWorkspaceRegions;
use crate::finished_memory_layout::FinishedMemoryLayout;
use crate::memory_layout_builder::MemoryLayoutBuilder;
use crate::unplaced_arena_array::UnplacedArenaArray;
use crate::weight_upload::WeightUpload;

#[derive(Clone, Debug, PartialEq)]
pub struct CudaMemoryLayout<TCacheArray = ArenaArray> {
    pub embedding: CudaEmbeddingRegions,
    pub attention: CudaAttentionRegions,
    pub layers: CudaDecoderStackRegions<TCacheArray>,
    pub final_norm: CudaRmsNormRegions,
    pub logit_regions: CudaLogitRegions,
    pub hidden_state_readout: CudaHiddenStateReadoutRegions,
    pub weight_uploads: Vec<WeightUpload>,
    pub workspace: CudaStepWorkspaceRegions,
    pub weights_and_workspace_bytes: u64,
    pub bytes_per_kv_page: u64,
    pub bytes_per_state_slot: u64,
    pub end_device_pointer: u64,
}

impl CudaMemoryLayout<UnplacedArenaArray> {
    /// # Errors
    ///
    /// Returns the [`CudaMemoryLayoutError`] of a decoder whose widths disagree with its heads, or whose regions overflow.
    pub fn of_weights_and_workspace(
        decoder_layout: &DecoderLayout,
        step_capacity: CudaStepCapacity,
        tokens_per_kv_page: NonZeroU32,
        logit_readout: CudaLogitReadout,
        hidden_state_readout: &CudaHiddenStateReadout,
        base_device_pointer: u64,
    ) -> Result<Self, CudaMemoryLayoutError> {
        let mut builder = MemoryLayoutBuilder::starting_at(base_device_pointer, tokens_per_kv_page);
        let DecoderLayout {
            embedding,
            attention,
            layers,
            final_norm,
            lm_head,
        } = decoder_layout;
        let embedding_regions = builder.embedding_regions(embedding);
        let attention_regions = builder.attention_regions(attention);
        let decoder_stack_regions = builder.decoder_stack_regions(
            layers,
            attention,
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
        let workspace =
            builder.workspace_regions(decoder_layout, attention_regions.widths, step_capacity);

        builder.finish().map(
            |FinishedMemoryLayout {
                 weight_uploads,
                 fixed_end_device_pointer,
                 bytes_per_kv_page,
                 bytes_per_state_slot,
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
                bytes_per_kv_page,
                bytes_per_state_slot,
                end_device_pointer: fixed_end_device_pointer,
            },
        )
    }

    /// # Errors
    ///
    /// Returns the [`CudaMemoryLayoutError`] of caches whose regions overflow.
    pub fn place_caches(
        self,
        cache_capacity: CudaCacheCapacity,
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
            bytes_per_kv_page,
            bytes_per_state_slot,
            end_device_pointer,
        } = self;
        let mut cache_builder = CacheLayoutBuilder::starting_at(end_device_pointer, cache_capacity);
        let layers = cache_builder.decoder_stack_regions(layers);

        cache_builder
            .end_device_pointer()
            .map(|end_device_pointer| CudaMemoryLayout {
                embedding,
                attention,
                layers,
                final_norm,
                logit_regions,
                hidden_state_readout,
                weight_uploads,
                workspace,
                weights_and_workspace_bytes,
                bytes_per_kv_page,
                bytes_per_state_slot,
                end_device_pointer,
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
        tokens_per_kv_page: NonZeroU32,
        logit_readout: CudaLogitReadout,
        hidden_state_readout: &CudaHiddenStateReadout,
        cache_capacity: CudaCacheCapacity,
        base_device_pointer: u64,
    ) -> Result<Self, CudaMemoryLayoutError> {
        CudaMemoryLayout::of_weights_and_workspace(
            decoder_layout,
            step_capacity,
            tokens_per_kv_page,
            logit_readout,
            hidden_state_readout,
            base_device_pointer,
        )
        .and_then(|fixed_layout| fixed_layout.place_caches(cache_capacity))
    }

    #[must_use]
    pub fn checked_kv_page_fragments(&self, kv_page: u32) -> Option<Vec<CudaDeviceRegion>> {
        self.key_value_caches()
            .into_iter()
            .flat_map(|CudaKeyValueRegions { keys, values }| {
                [keys.checked_unit(kv_page), values.checked_unit(kv_page)]
            })
            .collect()
    }

    #[must_use]
    pub fn checked_state_slot_fragments(&self, state_slot: u32) -> Option<Vec<CudaDeviceRegion>> {
        match &self.layers {
            CudaDecoderStackRegions::FullAttention(_) => Some(Vec::new()),
            CudaDecoderStackRegions::Hybrid(CudaHybridStackRegions { layers, .. }) => layers
                .iter()
                .flat_map(|CudaLayerRegions { token_mixer, .. }| match token_mixer {
                    CudaHybridTokenMixerRegions::GatedDeltaNet {
                        cache:
                            CudaRecurrentStateRegions {
                                query_convolution,
                                key_convolution,
                                value_convolution,
                                delta_rule,
                            },
                        ..
                    } => [
                        query_convolution,
                        key_convolution,
                        value_convolution,
                        delta_rule,
                    ]
                    .map(|array| array.checked_unit(state_slot))
                    .to_vec(),
                    CudaHybridTokenMixerRegions::GatedFullAttention { .. } => Vec::new(),
                })
                .collect(),
        }
    }

    fn key_value_caches(&self) -> Vec<&CudaKeyValueRegions> {
        match &self.layers {
            CudaDecoderStackRegions::FullAttention(layers) => layers
                .iter()
                .map(
                    |CudaLayerRegions {
                         token_mixer: CudaFullAttentionRegions { cache, .. },
                         ..
                     }| cache,
                )
                .collect(),
            CudaDecoderStackRegions::Hybrid(CudaHybridStackRegions { layers, .. }) => layers
                .iter()
                .flat_map(|CudaLayerRegions { token_mixer, .. }| match token_mixer {
                    CudaHybridTokenMixerRegions::GatedDeltaNet { .. } => Vec::new(),
                    CudaHybridTokenMixerRegions::GatedFullAttention { cache, .. } => vec![cache],
                })
                .collect(),
        }
    }
}
