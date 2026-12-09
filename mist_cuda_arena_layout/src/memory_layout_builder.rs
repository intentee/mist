use std::collections::BTreeMap;
use std::iter;
use std::num::NonZeroU32;
use std::num::NonZeroU64;

use mist_argmax_slice_reduction::highest_vocabulary_logit_row::HighestVocabularyLogitRow;
use mist_attention_query_tile::attention_query_tile::AttentionQueryTile;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_decision_head_program_ir::readout_affine::ReadoutAffine;
use mist_decision_head_program_ir::readout_bias::ReadoutBias;
use mist_decision_head_program_ir::readout_instruction::ReadoutInstruction;
use mist_decision_head_program_ir::readout_layer_norm::ReadoutLayerNorm;
use mist_decision_head_program_ir::readout_operation::ReadoutOperation;
use mist_decision_head_program_ir::readout_tensor_rows::ReadoutTensorRows;
use mist_delta_rule_token_gate::delta_rule_token_gate::DeltaRuleTokenGate;
use mist_dense_float_dtype::dense_float_dtype::DenseFloatDtype;
use mist_dtype::safetensors_dtype::SafetensorsDtype;
use mist_nvfp4_activation_quantization::nvfp4_input_global_scale::Nvfp4InputGlobalScale;
use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;
use mist_segment_chunk::segment_chunk::SegmentChunk;
use mist_transformer_decoder_tensor_inventory::attention_heads_layout::AttentionHeadsLayout;
use mist_transformer_decoder_tensor_inventory::attention_layout::AttentionLayout;
use mist_transformer_decoder_tensor_inventory::decoder_layer_layout::DecoderLayerLayout;
use mist_transformer_decoder_tensor_inventory::decoder_layout::DecoderLayout;
use mist_transformer_decoder_tensor_inventory::decoder_stack_layout::DecoderStackLayout;
use mist_transformer_decoder_tensor_inventory::delta_rule_heads_layout::DeltaRuleHeadsLayout;
use mist_transformer_decoder_tensor_inventory::embedding_layout::EmbeddingLayout;
use mist_transformer_decoder_tensor_inventory::fp8_e4m3_projection_weights::Fp8E4m3ProjectionWeights;
use mist_transformer_decoder_tensor_inventory::full_attention_layout::FullAttentionLayout;
use mist_transformer_decoder_tensor_inventory::gated_delta_net_layout::GatedDeltaNetLayout;
use mist_transformer_decoder_tensor_inventory::hybrid_stack_layout::HybridStackLayout;
use mist_transformer_decoder_tensor_inventory::hybrid_token_mixer_layout::HybridTokenMixerLayout;
use mist_transformer_decoder_tensor_inventory::kv_cache_scale_tensors::KvCacheScaleTensors;
use mist_transformer_decoder_tensor_inventory::lm_head_layout::LmHeadLayout;
use mist_transformer_decoder_tensor_inventory::low_rank_adaptation::LowRankAdaptation;
use mist_transformer_decoder_tensor_inventory::mixture_of_experts_layout::MixtureOfExpertsLayout;
use mist_transformer_decoder_tensor_inventory::mlp_layout::MlpLayout;
use mist_transformer_decoder_tensor_inventory::nvfp4_projection_weights::Nvfp4ProjectionWeights;
use mist_transformer_decoder_tensor_inventory::nvfp4_swiglu_expert::Nvfp4SwigluExpert;
use mist_transformer_decoder_tensor_inventory::nvfp4_weight_global_scale_form::Nvfp4WeightGlobalScaleForm;
use mist_transformer_decoder_tensor_inventory::projection_adaptation::ProjectionAdaptation;
use mist_transformer_decoder_tensor_inventory::projection_input_width::ProjectionInputWidth;
use mist_transformer_decoder_tensor_inventory::projection_layout::ProjectionLayout;
use mist_transformer_decoder_tensor_inventory::projection_shape::ProjectionShape;
use mist_transformer_decoder_tensor_inventory::projection_weights::ProjectionWeights;
use mist_transformer_decoder_tensor_inventory::rms_norm_layout::RmsNormLayout;
use mist_transformer_decoder_tensor_inventory::shared_delta_net_layout::SharedDeltaNetLayout;
use mist_transformer_decoder_tensor_inventory::swiglu_mlp_layout::SwigluMlpLayout;
use mist_transformer_decoder_tensor_inventory::unquantized_projection_weights::UnquantizedProjectionWeights;

use crate::arena_cursor::ArenaCursor;
use crate::attention_widths::AttentionWidths;
use crate::concatenated_rows_region::ConcatenatedRowsRegion;
use crate::constants::FIXED_REGION_ALIGNMENT;
use crate::constants::KERNEL_RECURRENT_STATE_DTYPE;
use crate::cuda_activation_store_and_kv_page_size::CudaActivationStoreAndKvPageSize;
use crate::cuda_attention_norm_and_output_weight_regions::CudaAttentionNormAndOutputWeightRegions;
use crate::cuda_attention_regions::CudaAttentionRegions;
use crate::cuda_attention_workspace_regions::CudaAttentionWorkspaceRegions;
use crate::cuda_bf16_projection_weights::CudaBf16ProjectionWeights;
use crate::cuda_decoder_stack_regions::CudaDecoderStackRegions;
use crate::cuda_delta_net_beta_and_decay_projections::CudaDeltaNetBetaAndDecayProjections;
use crate::cuda_delta_net_fp8_e4m3_input_projections::CudaDeltaNetFp8E4m3InputProjections;
use crate::cuda_delta_net_input_projections::CudaDeltaNetInputProjections;
use crate::cuda_delta_net_regions::CudaDeltaNetRegions;
use crate::cuda_delta_net_separate_input_projections::CudaDeltaNetSeparateInputProjections;
use crate::cuda_delta_net_weight_regions::CudaDeltaNetWeightRegions;
use crate::cuda_delta_net_workspace_regions::CudaDeltaNetWorkspaceRegions;
use crate::cuda_embedding_regions::CudaEmbeddingRegions;
use crate::cuda_fp8_e4m3_input_regions::CudaFp8E4m3InputRegions;
use crate::cuda_fp8_e4m3_projection_weights::CudaFp8E4m3ProjectionWeights;
use crate::cuda_fp8_e4m3_weight_rows::CudaFp8E4m3WeightRows;
use crate::cuda_full_attention_regions::CudaFullAttentionRegions;
use crate::cuda_gated_attention_input_projections::CudaGatedAttentionInputProjections;
use crate::cuda_hidden_state_readout::CudaHiddenStateReadout;
use crate::cuda_hidden_state_readout_regions::CudaHiddenStateReadoutRegions;
use crate::cuda_hybrid_stack_regions::CudaHybridStackRegions;
use crate::cuda_hybrid_token_mixer_regions::CudaHybridTokenMixerRegions;
use crate::cuda_key_value_regions::CudaKeyValueRegions;
use crate::cuda_kv_cache_element::CudaKvCacheElement;
use crate::cuda_kv_cache_scale_regions::CudaKvCacheScaleRegions;
use crate::cuda_layer_regions::CudaLayerRegions;
use crate::cuda_layout_scope::CudaLayoutScope;
use crate::cuda_lm_head_weight::CudaLmHeadWeight;
use crate::cuda_logit_readout::CudaLogitReadout;
use crate::cuda_logit_regions::CudaLogitRegions;
use crate::cuda_low_rank_update::CudaLowRankUpdate;
use crate::cuda_memory_layout_error::CudaMemoryLayoutError;
use crate::cuda_mixture_of_experts_regions::CudaMixtureOfExpertsRegions;
use crate::cuda_mixture_of_experts_workspace_regions::CudaMixtureOfExpertsWorkspaceRegions;
use crate::cuda_mlp_fused_gate_and_up_weights::CudaMlpFusedGateAndUpWeights;
use crate::cuda_mlp_gate_and_up_weights::CudaMlpGateAndUpWeights;
use crate::cuda_mlp_intermediate_regions::CudaMlpIntermediateRegions;
use crate::cuda_mlp_regions::CudaMlpRegions;
use crate::cuda_mlp_separate_gate_and_up_weights::CudaMlpSeparateGateAndUpWeights;
use crate::cuda_mlp_weight_regions::CudaMlpWeightRegions;
use crate::cuda_nvfp4_expert_input_global_scale_regions::CudaNvfp4ExpertInputGlobalScaleRegions;
use crate::cuda_nvfp4_expert_weight_regions::CudaNvfp4ExpertWeightRegions;
use crate::cuda_nvfp4_input_regions::CudaNvfp4InputRegions;
use crate::cuda_nvfp4_projection_weights::CudaNvfp4ProjectionWeights;
use crate::cuda_nvfp4_weight_rows::CudaNvfp4WeightRows;
use crate::cuda_projection_adaptation::CudaProjectionAdaptation;
use crate::cuda_projection_weights::CudaProjectionWeights;
use crate::cuda_readout_instruction_regions::CudaReadoutInstructionRegions;
use crate::cuda_readout_operation_regions::CudaReadoutOperationRegions;
use crate::cuda_readout_program_regions::CudaReadoutProgramRegions;
use crate::cuda_recurrent_state_fragment_indices::CudaRecurrentStateFragmentIndices;
use crate::cuda_recurrent_state_fragment_map::CudaRecurrentStateFragmentMap;
use crate::cuda_rms_norm_regions::CudaRmsNormRegions;
use crate::cuda_separate_attention_input_projections::CudaSeparateAttentionInputProjections;
use crate::cuda_step_capacity::CudaStepCapacity;
use crate::cuda_step_metadata_region_byte_offsets::CudaStepMetadataRegionByteOffsets;
use crate::cuda_step_metadata_regions::CudaStepMetadataRegions;
use crate::cuda_step_workspace_regions::CudaStepWorkspaceRegions;
use crate::cuda_swiglu_mlp_regions::CudaSwigluMlpRegions;
use crate::cuda_token_granularity::CudaTokenGranularity;
use crate::delta_net_state_fragment_byte_counts::DeltaNetStateFragmentByteCounts;
use crate::delta_net_widths::DeltaNetWidths;
use crate::device_weight_format::DeviceWeightFormat;
use crate::finished_memory_layout::FinishedMemoryLayout;
use crate::fp8_e4m3_weight_row_ranges::Fp8E4m3WeightRowRanges;
use crate::mixture_of_experts_widths::MixtureOfExpertsWidths;
use crate::projection_input_quantization::ProjectionInputQuantization;
use crate::row_range::RowRange;
use crate::tensor_row_ranges::TensorRowRanges;
use crate::unplaced_kv_page_pool::UnplacedKvPagePool;
use crate::unplaced_layer_key_or_value_slice_of_every_kv_page::UnplacedLayerKeyOrValueSliceOfEveryKvPage;
use crate::weight_upload::WeightUpload;
use crate::weight_upload_source::WeightUploadSource;

pub struct MemoryLayoutBuilder {
    fixed_cursor: ArenaCursor,
    token_granularity: CudaTokenGranularity,
    weight_uploads: Vec<WeightUpload>,
    widest_low_rank: u32,
    widest_fp8_e4m3_input_column_count: u32,
    widest_nvfp4_input_row_bytes: Option<Nvfp4RowBytes>,
    nvfp4_input_global_scales_by_tensor_names: BTreeMap<Vec<String>, CudaDeviceRegion>,
    widest_intermediate_width: u32,
    widest_mixture_of_experts: MixtureOfExpertsWidths,
    bytes_per_kv_page: u64,
    recurrent_state_fragment_byte_counts: Vec<u64>,
}

impl MemoryLayoutBuilder {
    pub const fn starting_at(
        base_device_pointer: u64,
        token_granularity: CudaTokenGranularity,
    ) -> Self {
        Self {
            fixed_cursor: ArenaCursor::starting_at(base_device_pointer),
            token_granularity,
            weight_uploads: Vec::new(),
            widest_low_rank: 0,
            widest_fp8_e4m3_input_column_count: 0,
            widest_nvfp4_input_row_bytes: None,
            nvfp4_input_global_scales_by_tensor_names: BTreeMap::new(),
            widest_intermediate_width: 0,
            widest_mixture_of_experts: MixtureOfExpertsWidths {
                routed_and_shared_expert_count: 0,
                routed_and_shared_experts_per_token: 0,
                expert_down_input_row_bytes: None,
                expert_gate_and_up_width: 0,
            },
            bytes_per_kv_page: 0,
            recurrent_state_fragment_byte_counts: Vec::new(),
        }
    }

    pub fn attention_regions(&mut self, attention: &AttentionLayout) -> CudaAttentionRegions {
        let AttentionLayout {
            heads:
                heads @ AttentionHeadsLayout {
                    query_head_count,
                    key_value_head_count,
                    head_dimension,
                },
            rotary_position_embedding,
            ..
        } = *attention;
        let widths = AttentionWidths {
            query_width: self.fixed_cursor.checked_nonzero(
                query_head_count.checked_mul(head_dimension),
                CudaMemoryLayoutError::WidthOverflow,
            ),
            key_value_width: self.fixed_cursor.checked_nonzero(
                key_value_head_count.checked_mul(head_dimension),
                CudaMemoryLayoutError::WidthOverflow,
            ),
            rotated_pair_count: self.fixed_cursor.checked_nonzero(
                NonZeroU32::new(rotary_position_embedding.rotated_dimensions_per_head.get() / 2),
                CudaMemoryLayoutError::RotaryEmbeddingWithoutPairs,
            ),
        };
        let rotary_inverse_frequencies = self.fixed_cursor.region_of_elements(
            &[widths.rotated_pair_count.get()],
            size_of::<f64>(),
            FIXED_REGION_ALIGNMENT,
        );

        self.weight_uploads.push(WeightUpload {
            region: rotary_inverse_frequencies,
            source: WeightUploadSource::RotaryInverseFrequencies(rotary_position_embedding),
        });

        CudaAttentionRegions {
            layout: *attention,
            widths,
            rotary_inverse_frequencies,
            score_scale: heads.score_scale(),
            kv_cache_element: self.kv_cache_element(attention.kv_cache_dtype),
        }
    }

    pub fn decoder_stack_regions(
        &mut self,
        layers: &DecoderStackLayout,
        attention_regions: &CudaAttentionRegions,
        width: NonZeroU32,
        token_budget: u32,
    ) -> CudaDecoderStackRegions<UnplacedLayerKeyOrValueSliceOfEveryKvPage> {
        let heads = &attention_regions.layout.heads;
        let kv_cache_element = attention_regions.kv_cache_element;
        let key_or_value_slice_byte_count = self.key_or_value_slice_byte_count(attention_regions);

        match layers {
            DecoderStackLayout::FullAttention(layers) => CudaDecoderStackRegions::FullAttention(
                layers
                    .iter()
                    .map(|layer| {
                        self.layer_regions(layer, width, &|builder, attention| {
                            CudaFullAttentionRegions {
                                layout: Box::new(attention.clone()),
                                input_projections: {
                                    let query = builder.projection(
                                        &attention.query_projection,
                                        &[
                                            &attention.query_projection,
                                            &attention.key_projection,
                                            &attention.value_projection,
                                        ],
                                    );

                                    builder.separate_attention_input_projections(attention, query)
                                },
                                weights: builder.attention_weight_regions(attention, heads),
                                cache: {
                                    let scales =
                                        builder.kv_cache_scale_regions(kv_cache_element, attention);

                                    builder.next_key_value_slices(
                                        key_or_value_slice_byte_count,
                                        scales,
                                    )
                                },
                            }
                        })
                    })
                    .collect(),
            ),
            DecoderStackLayout::Hybrid(hybrid_layers) => {
                CudaDecoderStackRegions::Hybrid(self.hybrid_stack_regions(
                    hybrid_layers,
                    heads,
                    kv_cache_element,
                    key_or_value_slice_byte_count,
                    width,
                    token_budget,
                ))
            }
        }
    }

    pub fn embedding_regions(
        &mut self,
        embedding: &EmbeddingLayout,
        scope: CudaLayoutScope,
    ) -> CudaEmbeddingRegions {
        let device_format = DeviceWeightFormat::of_checkpoint_dtype(embedding.dtype);

        CudaEmbeddingRegions {
            layout: embedding.clone(),
            rows: match scope {
                CudaLayoutScope::WholeModel => self.tensor_rows(
                    &embedding.tensor_name,
                    embedding.width,
                    vec![RowRange {
                        first_row: 0,
                        row_count: embedding.row_count.get(),
                    }],
                    device_format,
                ),
                CudaLayoutScope::SingleLayer(CudaActivationStoreAndKvPageSize {
                    activation_store,
                    ..
                }) => {
                    let required_byte_count = self.fixed_cursor.checked_byte_count_of_elements(
                        &[embedding.row_count.get(), embedding.width.get()],
                        device_format.element_byte_count(),
                    );

                    if required_byte_count != activation_store.byte_count {
                        self.fixed_cursor.reject(
                            CudaMemoryLayoutError::ActivationStoreByteCountMismatch {
                                required_byte_count,
                                region_byte_count: activation_store.byte_count,
                            },
                        );
                    }

                    activation_store
                }
            },
        }
    }

    pub fn finish(
        self,
        scope: CudaLayoutScope,
    ) -> Result<FinishedMemoryLayout, CudaMemoryLayoutError> {
        let Self {
            fixed_cursor,
            weight_uploads,
            bytes_per_kv_page,
            recurrent_state_fragment_byte_counts,
            ..
        } = self;

        fixed_cursor
            .end_device_pointer()
            .and_then(|fixed_end_device_pointer| {
                match scope {
                    CudaLayoutScope::WholeModel => NonZeroU64::new(bytes_per_kv_page)
                        .ok_or(CudaMemoryLayoutError::DecoderWithoutFullAttentionLayers),
                    CudaLayoutScope::SingleLayer(CudaActivationStoreAndKvPageSize {
                        whole_model_bytes_per_kv_page,
                        ..
                    }) => (bytes_per_kv_page <= whole_model_bytes_per_kv_page.get())
                        .then_some(whole_model_bytes_per_kv_page)
                        .ok_or(
                            CudaMemoryLayoutError::SingleLayerKvSlicesExceedWholeModelKvPage {
                                single_layer_bytes_per_kv_page: bytes_per_kv_page,
                                whole_model_bytes_per_kv_page,
                            },
                        ),
                }
                .and_then(|bytes_per_kv_page| {
                    u64::try_from(FIXED_REGION_ALIGNMENT)
                        .ok()
                        .and_then(NonZeroU64::new)
                        .ok_or(CudaMemoryLayoutError::ArenaByteCountOverflow)
                        .and_then(|fragment_alignment| {
                            CudaRecurrentStateFragmentMap::packed(
                                &recurrent_state_fragment_byte_counts,
                                bytes_per_kv_page,
                                fragment_alignment,
                            )
                        })
                        .map(|recurrent_state_fragment_map| FinishedMemoryLayout {
                            weight_uploads,
                            fixed_end_device_pointer,
                            kv_page_pool: UnplacedKvPagePool {
                                bytes_per_kv_page,
                                tokens_per_kv_page: self.token_granularity.tokens_per_kv_page,
                            },
                            recurrent_state_fragment_map,
                        })
                })
            })
    }

    pub fn hidden_state_readout_regions(
        &mut self,
        hidden_state_readout: &CudaHiddenStateReadout,
        hidden_width: NonZeroU32,
        chunk_row_capacity: NonZeroU32,
    ) -> CudaHiddenStateReadoutRegions {
        match hidden_state_readout {
            CudaHiddenStateReadout::FinalHiddenStates => {
                CudaHiddenStateReadoutRegions::FinalHiddenStates
            }
            CudaHiddenStateReadout::Program(readout_program) => {
                let program_input_width = readout_program.input_width();

                if program_input_width != hidden_width {
                    self.fixed_cursor.reject(
                        CudaMemoryLayoutError::ReadoutProgramInputWidthMismatch {
                            program_input_width,
                            hidden_width,
                        },
                    );
                }

                let final_hidden_state_rows = self.fixed_cursor.region_of_elements(
                    &[chunk_row_capacity.get(), hidden_width.get()],
                    size_of::<u16>(),
                    FIXED_REGION_ALIGNMENT,
                );
                let instructions = readout_program
                    .instructions()
                    .iter()
                    .map(|instruction| {
                        self.readout_instruction_regions(instruction, chunk_row_capacity)
                    })
                    .collect();

                CudaHiddenStateReadoutRegions::Program(CudaReadoutProgramRegions {
                    final_hidden_state_rows,
                    instructions,
                    chunk_row_capacity,
                    returned_width: readout_program.returned_width(),
                })
            }
        }
    }

    pub fn logit_regions(
        &mut self,
        logit_readout: CudaLogitReadout,
        lm_head: &LmHeadLayout,
        CudaEmbeddingRegions {
            layout:
                EmbeddingLayout {
                    row_count,
                    width,
                    dtype,
                    ..
                },
            rows,
        }: &CudaEmbeddingRegions,
        batch_row_capacity: NonZeroU32,
    ) -> CudaLogitRegions {
        let lm_head = match logit_readout {
            CudaLogitReadout::Enabled => match lm_head {
                LmHeadLayout::NotInModel => {
                    self.fixed_cursor
                        .reject(CudaMemoryLayoutError::LogitReadoutWithoutLmHead);

                    return CudaLogitRegions::NotLaidOut;
                }
                LmHeadLayout::TiedToEmbedding => CudaLmHeadWeight {
                    rows: *rows,
                    dtype: *dtype,
                },
                LmHeadLayout::Untied { tensor_name } => CudaLmHeadWeight {
                    rows: self.bf16_rows(
                        tensor_name,
                        *width,
                        vec![RowRange {
                            first_row: 0,
                            row_count: row_count.get(),
                        }],
                    ),
                    dtype: DenseFloatDtype::Bf16,
                },
            },
            CudaLogitReadout::Disabled => return CudaLogitRegions::NotLaidOut,
        };

        CudaLogitRegions::LaidOut {
            lm_head,
            logits: self.fixed_cursor.region_of_elements(
                &[batch_row_capacity.get(), row_count.get()],
                size_of::<f32>(),
                FIXED_REGION_ALIGNMENT,
            ),
            vocabulary_token_bits: self.fixed_cursor.region_of_elements(
                &[row_count.get().div_ceil(u32::BITS)],
                size_of::<u32>(),
                FIXED_REGION_ALIGNMENT,
            ),
            highest_logits: self.fixed_cursor.region_of_elements(
                &[batch_row_capacity.get()],
                HighestVocabularyLogitRow::row_byte_count(),
                FIXED_REGION_ALIGNMENT,
            ),
        }
    }

    pub fn rms_norm_regions(
        &mut self,
        norm: &RmsNormLayout,
        width: NonZeroU32,
    ) -> CudaRmsNormRegions {
        CudaRmsNormRegions {
            layout: norm.clone(),
            scale: self.norm_scales(norm, width),
        }
    }

    pub fn workspace_regions(
        &mut self,
        DecoderLayout {
            embedding: EmbeddingLayout { width, .. },
            ..
        }: &DecoderLayout,
        attention_widths: AttentionWidths,
        attention_heads: AttentionHeadsLayout,
        CudaStepCapacity {
            token_budget,
            batch_row_capacity,
            kv_page_table_entry_count,
            attention_key_split_record_capacity,
            mid_segment_snapshot_capacity,
            ..
        }: CudaStepCapacity,
    ) -> CudaStepWorkspaceRegions {
        let tokens = token_budget.get();
        let intermediate_width = self.widest_intermediate_width;

        CudaStepWorkspaceRegions {
            metadata: self.step_metadata_regions(
                tokens,
                batch_row_capacity.get(),
                mid_segment_snapshot_capacity,
            ),
            kv_page_tables: self.u32_elements(kv_page_table_entry_count.get()),
            recurrent_state_fragment_addresses: self
                .recurrent_state_fragment_address_table(batch_row_capacity),
            hidden: self.bf16_activations(tokens, width.get()),
            residual: self.bf16_activations(tokens, width.get()),
            normalized: self.bf16_activations(tokens, width.get()),
            mixed: self.bf16_activations(tokens, width.get()),
            final_hidden: self.bf16_activations(tokens, width.get()),
            attention: self.attention_workspace_regions(
                attention_widths,
                attention_heads,
                tokens,
                attention_key_split_record_capacity,
            ),
            mlp_intermediates: self.mlp_intermediate_regions(tokens, intermediate_width),
            mixture_of_experts: self.mixture_of_experts_workspace_regions(tokens, width.get()),
            low_rank_rows: self.fixed_cursor.region_of_elements(
                &[tokens, self.widest_low_rank],
                size_of::<f32>(),
                FIXED_REGION_ALIGNMENT,
            ),
            fp8_e4m3_inputs: CudaFp8E4m3InputRegions {
                code_rows: self.fixed_cursor.region_of_elements(
                    &[tokens, self.widest_fp8_e4m3_input_column_count],
                    size_of::<u8>(),
                    FIXED_REGION_ALIGNMENT,
                ),
                token_scales: self.fixed_cursor.region_of_elements(
                    &[
                        tokens,
                        u32::from(self.widest_fp8_e4m3_input_column_count > 0),
                    ],
                    size_of::<f32>(),
                    FIXED_REGION_ALIGNMENT,
                ),
            },
            nvfp4_inputs: CudaNvfp4InputRegions {
                packed_code_rows: self.fixed_cursor.region_of_elements(
                    &[
                        tokens,
                        self.widest_nvfp4_input_row_bytes
                            .map_or(0, |row_bytes| row_bytes.packed_byte_count().get()),
                    ],
                    size_of::<u8>(),
                    FIXED_REGION_ALIGNMENT,
                ),
                block_scale_rows: self.fixed_cursor.region_of_elements(
                    &[
                        tokens,
                        self.widest_nvfp4_input_row_bytes
                            .map_or(0, |row_bytes| row_bytes.block_scale_byte_count().get()),
                    ],
                    size_of::<u8>(),
                    FIXED_REGION_ALIGNMENT,
                ),
            },
            readout_rows: self.bf16_activations(tokens, width.get()),
        }
    }

    fn attention_weight_regions(
        &mut self,
        FullAttentionLayout {
            output_projection,
            query_norm,
            key_norm,
            ..
        }: &FullAttentionLayout,
        &AttentionHeadsLayout { head_dimension, .. }: &AttentionHeadsLayout,
    ) -> CudaAttentionNormAndOutputWeightRegions {
        CudaAttentionNormAndOutputWeightRegions {
            output: self.projection(output_projection, &[output_projection]),
            query_norm_scale: self.norm_scales(query_norm, head_dimension),
            key_norm_scale: self.norm_scales(key_norm, head_dimension),
        }
    }

    fn attention_workspace_regions(
        &mut self,
        AttentionWidths {
            query_width,
            key_value_width,
            rotated_pair_count,
        }: AttentionWidths,
        AttentionHeadsLayout {
            query_head_count, ..
        }: AttentionHeadsLayout,
        tokens: u32,
        key_split_record_capacity: NonZeroU32,
    ) -> CudaAttentionWorkspaceRegions {
        let query_width = query_width.get();
        let key_value_width = key_value_width.get();
        let records = key_split_record_capacity.get();

        CudaAttentionWorkspaceRegions {
            queries: self.bf16_activations(tokens, query_width),
            normalized_queries: self.bf16_activations(tokens, query_width),
            gates: self.bf16_activations(tokens, query_width),
            keys: self.bf16_activations(tokens, key_value_width),
            normalized_keys: self.bf16_activations(tokens, key_value_width),
            rotary_cosines: self.f64_elements(&[tokens, rotated_pair_count.get()]),
            rotary_sines: self.f64_elements(&[tokens, rotated_pair_count.get()]),
            values: self.bf16_activations(tokens, key_value_width),
            attended: self.bf16_activations(tokens, query_width),
            gated: self.bf16_activations(tokens, query_width),
            key_split_partial_weighted_values: self.f32_elements(&[records, query_width]),
            key_split_partial_score_maxima: self.f32_elements(&[records, query_head_count.get()]),
            key_split_partial_weight_sums: self.f32_elements(&[records, query_head_count.get()]),
            key_split_fold_counters: self.fixed_cursor.region_of_elements(
                &[tokens, query_head_count.get()],
                size_of::<u32>(),
                FIXED_REGION_ALIGNMENT,
            ),
        }
    }

    fn bf16_activations(&mut self, token_count: u32, width: u32) -> CudaDeviceRegion {
        self.fixed_cursor.region_of_elements(
            &[token_count, width],
            size_of::<u16>(),
            FIXED_REGION_ALIGNMENT,
        )
    }

    fn bf16_projection_pieces<const PIECE_COUNT: usize>(
        &mut self,
        tensor_name: &str,
        adaptation: &ProjectionAdaptation,
        input_width: NonZeroU32,
        piece_row_ranges: [Vec<RowRange>; PIECE_COUNT],
    ) -> CudaBf16ProjectionWeights<PIECE_COUNT> {
        let pieces = piece_row_ranges
            .clone()
            .map(|row_ranges| self.bf16_rows(tensor_name, input_width, row_ranges));

        CudaBf16ProjectionWeights {
            pieces,
            adaptation: match adaptation {
                ProjectionAdaptation::LowRank(low_rank_adaptation) => {
                    let LowRankAdaptation {
                        down_tensor_name,
                        up_tensor_name,
                        rank,
                        scale,
                    } = low_rank_adaptation.as_ref();

                    self.widest_low_rank = self.widest_low_rank.max(rank.get());

                    CudaProjectionAdaptation::LowRank(Box::new(CudaLowRankUpdate {
                        down: self.tensor_rows(
                            down_tensor_name,
                            input_width,
                            vec![RowRange {
                                first_row: 0,
                                row_count: rank.get(),
                            }],
                            DeviceWeightFormat::F32,
                        ),
                        up_pieces: piece_row_ranges.map(|row_ranges| {
                            self.tensor_rows(
                                up_tensor_name,
                                *rank,
                                row_ranges,
                                DeviceWeightFormat::F32,
                            )
                        }),
                        rank: *rank,
                        scale: *scale,
                    }))
                }
                ProjectionAdaptation::Unadapted => CudaProjectionAdaptation::Unadapted,
            },
        }
    }

    fn bf16_rows(
        &mut self,
        tensor_name: &str,
        row_width: NonZeroU32,
        row_ranges: Vec<RowRange>,
    ) -> CudaDeviceRegion {
        self.tensor_rows(tensor_name, row_width, row_ranges, DeviceWeightFormat::Bf16)
    }

    fn checked_query_and_gate_piece_row_ranges(
        &mut self,
        ProjectionLayout {
            weights,
            shape: ProjectionShape { output_width, .. },
        }: &ProjectionLayout,
        &AttentionHeadsLayout {
            query_head_count,
            head_dimension,
            ..
        }: &AttentionHeadsLayout,
    ) -> [Vec<RowRange>; 2] {
        let head_dimension = head_dimension.get();
        let query_and_gate_width = u64::from(query_head_count.get())
            .saturating_mul(u64::from(head_dimension))
            .saturating_mul(2);

        if query_and_gate_width != u64::from(output_width.get()) {
            self.fixed_cursor
                .reject(CudaMemoryLayoutError::QueryAndGateWidthMismatch {
                    projection_name: weights.checkpoint_name().to_owned(),
                    output_width: output_width.get(),
                    query_and_gate_width,
                });
        }

        [0, head_dimension].map(|offset_in_head| {
            iter::successors(Some(offset_in_head), |first_row| {
                first_row.checked_add(head_dimension.saturating_mul(2))
            })
            .take_while(|&first_row| first_row < output_width.get())
            .map(|first_row| RowRange {
                first_row,
                row_count: head_dimension,
            })
            .collect()
        })
    }

    fn concatenated_fp8_e4m3_weight_rows(
        &mut self,
        pieces: &[Fp8E4m3WeightRowRanges<'_>],
        input_width: NonZeroU32,
    ) -> CudaFp8E4m3WeightRows {
        let tensor_row_ranges_of = |tensor_name_of: fn(&Fp8E4m3ProjectionWeights) -> &String| {
            pieces
                .iter()
                .map(
                    |Fp8E4m3WeightRowRanges {
                         weights,
                         row_ranges,
                     }| TensorRowRanges {
                        tensor_name: tensor_name_of(weights).clone(),
                        row_ranges: row_ranges.clone(),
                    },
                )
                .collect()
        };
        let code_row_ranges =
            tensor_row_ranges_of(|Fp8E4m3ProjectionWeights { tensor_names, .. }| {
                &tensor_names.weight
            });
        let scale_row_ranges =
            tensor_row_ranges_of(|Fp8E4m3ProjectionWeights { tensor_names, .. }| {
                &tensor_names.weight_scale
            });

        self.widest_fp8_e4m3_input_column_count = self
            .widest_fp8_e4m3_input_column_count
            .max(input_width.get());

        CudaFp8E4m3WeightRows {
            code_rows: self
                .concatenated_tensor_rows(
                    code_row_ranges,
                    input_width,
                    DeviceWeightFormat::StoredBytes,
                )
                .region,
            output_channel_scales: self
                .concatenated_tensor_rows(
                    scale_row_ranges,
                    NonZeroU32::MIN,
                    DeviceWeightFormat::F32,
                )
                .region,
        }
    }

    fn concatenated_projection_rows(
        &mut self,
        projections: &[&ProjectionLayout],
        input_width: NonZeroU32,
    ) -> ConcatenatedRowsRegion {
        self.concatenated_tensor_rows(
            projections
                .iter()
                .map(
                    |ProjectionLayout {
                         weights,
                         shape: ProjectionShape { output_width, .. },
                     }| TensorRowRanges {
                        tensor_name: weights.checkpoint_name().to_owned(),
                        row_ranges: vec![RowRange {
                            first_row: 0,
                            row_count: output_width.get(),
                        }],
                    },
                )
                .collect(),
            input_width,
            DeviceWeightFormat::Bf16,
        )
    }

    fn concatenated_tensor_rows(
        &mut self,
        tensor_row_ranges: Vec<TensorRowRanges>,
        row_width: NonZeroU32,
        device_format: DeviceWeightFormat,
    ) -> ConcatenatedRowsRegion {
        let row_count = self.fixed_cursor.checked_width(
            tensor_row_ranges
                .iter()
                .flat_map(|TensorRowRanges { row_ranges, .. }| row_ranges)
                .try_fold(
                    0_u32,
                    |row_count,
                     &RowRange {
                         row_count: range_row_count,
                         ..
                     }| row_count.checked_add(range_row_count),
                ),
        );
        let region = self.fixed_cursor.region_of_elements(
            &[row_count, row_width.get()],
            device_format.element_byte_count(),
            FIXED_REGION_ALIGNMENT,
        );

        self.weight_uploads.push(WeightUpload {
            region,
            source: WeightUploadSource::ConcatenatedTensorRows {
                tensor_row_ranges,
                row_width,
                device_format,
            },
        });

        ConcatenatedRowsRegion { region, row_count }
    }

    fn delta_net_beta_and_decay_projections(
        &mut self,
        beta_and_decay_projections @ [beta_projection, decay_projection]: [&ProjectionLayout; 2],
        projections_sharing_the_input: &[&ProjectionLayout],
    ) -> CudaDeltaNetBetaAndDecayProjections {
        if beta_and_decay_projections
            .into_iter()
            .all(Self::is_unadapted_unquantized)
        {
            let ConcatenatedRowsRegion { region, row_count } = self.concatenated_projection_rows(
                &beta_and_decay_projections,
                beta_projection.shape.input_width.columns(),
            );

            CudaDeltaNetBetaAndDecayProjections::BetaThenDecayRows {
                weight: region,
                output_column_count: self.fixed_cursor.checked_nonzero(
                    NonZeroU32::new(row_count),
                    CudaMemoryLayoutError::WidthOverflow,
                ),
            }
        } else {
            CudaDeltaNetBetaAndDecayProjections::Separate {
                beta: self.projection(beta_projection, projections_sharing_the_input),
                decay: self.projection(decay_projection, projections_sharing_the_input),
            }
        }
    }

    fn delta_net_input_projections(
        &mut self,
        projections @ [
            query_key_value_projection,
            output_gate_projection,
            beta_projection,
            decay_projection,
        ]: [&ProjectionLayout; 4],
    ) -> CudaDeltaNetInputProjections {
        if projections.into_iter().all(Self::is_unadapted_unquantized) {
            CudaDeltaNetInputProjections::Bf16Fused {
                weight: self
                    .concatenated_projection_rows(
                        &projections,
                        query_key_value_projection.shape.input_width.columns(),
                    )
                    .region,
            }
        } else {
            let projection_input_quantization = self.shared_input_quantization(&projections);

            match [
                &query_key_value_projection.weights,
                &output_gate_projection.weights,
            ] {
                [
                    ProjectionWeights::Fp8E4m3PerOutputChannel(query_key_value_weights),
                    ProjectionWeights::Fp8E4m3PerOutputChannel(output_gate_weights),
                ] => CudaDeltaNetInputProjections::Fp8E4m3QueryKeyValueAndOutputGateFused(
                    Box::new(CudaDeltaNetFp8E4m3InputProjections {
                        query_key_value_and_output_gate: self.concatenated_fp8_e4m3_weight_rows(
                            &[
                                Self::fp8_e4m3_row_ranges_of_whole_projection(
                                    query_key_value_weights,
                                    query_key_value_projection,
                                ),
                                Self::fp8_e4m3_row_ranges_of_whole_projection(
                                    output_gate_weights,
                                    output_gate_projection,
                                ),
                            ],
                            query_key_value_projection.shape.input_width.columns(),
                        ),
                        beta_and_decay: self.delta_net_beta_and_decay_projections(
                            [beta_projection, decay_projection],
                            &projections,
                        ),
                    }),
                ),
                _ => CudaDeltaNetInputProjections::Separate(Box::new(
                    CudaDeltaNetSeparateInputProjections {
                        projection_input_quantization,
                        query_key_value: self.projection(query_key_value_projection, &projections),
                        output_gate: self.projection(output_gate_projection, &projections),
                        beta_and_decay: self.delta_net_beta_and_decay_projections(
                            [beta_projection, decay_projection],
                            &projections,
                        ),
                    },
                )),
            }
        }
    }

    fn delta_net_state_fragment_byte_counts(
        &mut self,
        SharedDeltaNetLayout {
            heads:
                DeltaRuleHeadsLayout {
                    query_key_head_dimension,
                    value_head_dimension,
                    ..
                },
            convolution_kernel_size,
            convolution_state_dtype,
            delta_rule_state_dtype,
            ..
        }: &SharedDeltaNetLayout,
        DeltaNetWidths {
            queries_keys_values,
            ..
        }: DeltaNetWidths,
    ) -> DeltaNetStateFragmentByteCounts {
        let convolution_state_element_byte_count = self.kernel_cache_element_byte_count(
            *convolution_state_dtype,
            KERNEL_RECURRENT_STATE_DTYPE,
            CudaMemoryLayoutError::ConvolutionStateDtypeUnsupported {
                declared_dtype: *convolution_state_dtype,
                kernel_dtype: KERNEL_RECURRENT_STATE_DTYPE.dtype().safetensors_dtype(),
            },
        );
        let delta_rule_state_element_byte_count = self.kernel_cache_element_byte_count(
            *delta_rule_state_dtype,
            KERNEL_RECURRENT_STATE_DTYPE,
            CudaMemoryLayoutError::DeltaRuleStateDtypeUnsupported {
                declared_dtype: *delta_rule_state_dtype,
                kernel_dtype: KERNEL_RECURRENT_STATE_DTYPE.dtype().safetensors_dtype(),
            },
        );
        let chunk_tokens = self.token_granularity.tokens_per_delta_rule_chunk.get();
        let open_chunk_rows_element_count = self.fixed_cursor.checked_value(
            chunk_tokens
                .checked_mul(value_head_dimension.get())
                .and_then(|residual_elements| residual_elements.checked_add(chunk_tokens))
                .and_then(|residual_and_log_decay_elements| {
                    chunk_tokens
                        .checked_mul(chunk_tokens)
                        .and_then(|residual_weight_elements| {
                            residual_and_log_decay_elements.checked_add(residual_weight_elements)
                        })
                }),
            CudaMemoryLayoutError::OpenChunkRowsFragmentElementCountExceedsU32,
        );

        let byte_counts = [
            self.fixed_cursor.checked_byte_count_of_elements(
                &[
                    convolution_kernel_size.get().saturating_sub(1),
                    queries_keys_values.get(),
                ],
                convolution_state_element_byte_count,
            ),
            self.fixed_cursor.checked_byte_count_of_elements(
                &[query_key_head_dimension.get(), value_head_dimension.get()],
                delta_rule_state_element_byte_count,
            ),
            self.fixed_cursor.checked_byte_count_of_elements(
                &[open_chunk_rows_element_count],
                delta_rule_state_element_byte_count,
            ),
            self.fixed_cursor.checked_byte_count_of_elements(
                &[chunk_tokens, query_key_head_dimension.get()],
                size_of::<u16>(),
            ),
        ]
        .map(|byte_count| {
            self.fixed_cursor
                .checked_byte_count(u64::try_from(byte_count).ok())
        });
        let [
            convolution,
            delta_rule_head,
            open_chunk_rows,
            open_chunk_keys,
        ] = byte_counts;

        DeltaNetStateFragmentByteCounts {
            convolution,
            delta_rule_head,
            open_chunk_rows,
            open_chunk_keys,
        }
    }

    fn delta_net_weight_regions(
        &mut self,
        GatedDeltaNetLayout {
            query_key_value_projection,
            output_gate_projection,
            beta_projection,
            decay_projection,
            convolution_kernel_tensor_name,
            a_log_tensor_name,
            dt_bias_tensor_name,
            output_norm,
            output_projection,
        }: &GatedDeltaNetLayout,
        SharedDeltaNetLayout {
            heads,
            convolution_kernel_size,
            ..
        }: &SharedDeltaNetLayout,
        DeltaNetWidths {
            queries_keys_values: query_key_value_width,
            ..
        }: DeltaNetWidths,
    ) -> CudaDeltaNetWeightRegions {
        let ProjectionLayout {
            weights,
            shape: ProjectionShape { output_width, .. },
        } = query_key_value_projection;

        if query_key_value_width != *output_width {
            self.fixed_cursor
                .reject(CudaMemoryLayoutError::QueryKeyValueWidthMismatch {
                    projection_name: weights.checkpoint_name().to_owned(),
                    output_width: output_width.get(),
                    query_key_value_width: query_key_value_width.get(),
                });
        }

        let input_projections = self.delta_net_input_projections([
            query_key_value_projection,
            output_gate_projection,
            beta_projection,
            decay_projection,
        ]);
        let convolution_weights = self.tensor_rows(
            convolution_kernel_tensor_name,
            *convolution_kernel_size,
            vec![RowRange {
                first_row: 0,
                row_count: query_key_value_width.get(),
            }],
            DeviceWeightFormat::F32,
        );
        let per_value_head = |builder: &mut Self, tensor_name: &str| {
            builder.tensor_rows(
                tensor_name,
                NonZeroU32::MIN,
                vec![RowRange {
                    first_row: 0,
                    row_count: heads.value_head_count.get(),
                }],
                DeviceWeightFormat::F64,
            )
        };

        CudaDeltaNetWeightRegions {
            input_projections,
            convolution_weights,
            decay_rates: self.delta_rule_decay_rates(a_log_tensor_name, heads.value_head_count),
            dt_biases: per_value_head(self, dt_bias_tensor_name),
            norm_scale: self.norm_scales(output_norm, heads.value_head_dimension),
            output: self.projection(output_projection, &[output_projection]),
        }
    }

    fn delta_net_widths(
        &mut self,
        DeltaRuleHeadsLayout {
            query_key_head_count,
            query_key_head_dimension,
            value_head_count,
            value_head_dimension,
        }: &DeltaRuleHeadsLayout,
    ) -> DeltaNetWidths {
        let query_or_key = self.fixed_cursor.checked_nonzero(
            query_key_head_count.checked_mul(*query_key_head_dimension),
            CudaMemoryLayoutError::WidthOverflow,
        );
        let value = self.fixed_cursor.checked_nonzero(
            value_head_count.checked_mul(*value_head_dimension),
            CudaMemoryLayoutError::WidthOverflow,
        );

        let queries_and_keys = self.fixed_cursor.checked_nonzero(
            query_or_key.checked_add(query_or_key.get()),
            CudaMemoryLayoutError::WidthOverflow,
        );

        DeltaNetWidths {
            queries_or_keys: query_or_key,
            values: value,
            queries_and_keys,
            queries_keys_values: self.fixed_cursor.checked_nonzero(
                queries_and_keys.checked_add(value.get()),
                CudaMemoryLayoutError::WidthOverflow,
            ),
        }
    }

    fn delta_net_workspace_regions(
        &mut self,
        DeltaRuleHeadsLayout {
            value_head_count, ..
        }: &DeltaRuleHeadsLayout,
        DeltaNetWidths {
            queries_or_keys: query_key_width,
            values: value_width,
            queries_keys_values: query_key_value_width,
            ..
        }: DeltaNetWidths,
        tokens: u32,
    ) -> CudaDeltaNetWorkspaceRegions {
        let value_heads = value_head_count.get();
        let query_key_width = query_key_width.get();
        let value_width = value_width.get();
        let query_key_value_width = query_key_value_width.get();
        let token_gate_inputs_per_token = self
            .fixed_cursor
            .checked_width(value_heads.checked_add(value_heads));

        CudaDeltaNetWorkspaceRegions {
            queries_keys_values: self.bf16_activations(tokens, query_key_value_width),
            convolved_queries_keys_values: self.bf16_activations(tokens, query_key_value_width),
            normalized_queries: self.bf16_activations(tokens, query_key_width),
            normalized_keys: self.bf16_activations(tokens, query_key_width),
            output_gates: self.bf16_activations(tokens, value_width),
            token_gate_inputs: self.bf16_activations(tokens, token_gate_inputs_per_token),
            token_gates: self.fixed_cursor.region_of_elements(
                &[tokens, value_heads],
                size_of::<DeltaRuleTokenGate>(),
                FIXED_REGION_ALIGNMENT,
            ),
            delta_outputs: self.bf16_activations(tokens, value_width),
            normalized_outputs: self.bf16_activations(tokens, value_width),
            chunk_residual_weights: self.f32_chunk_rows(tokens, value_heads),
            chunk_query_coefficients: self.f32_chunk_rows(tokens, value_heads),
            decays_to_chunk_end: self.f32_chunk_rows(tokens, value_heads),
            decays_since_chunk_start: self.fixed_cursor.region_of_elements(
                &[tokens, value_heads],
                size_of::<f32>(),
                FIXED_REGION_ALIGNMENT,
            ),
        }
    }

    fn delta_rule_decay_rates(
        &mut self,
        a_log_tensor_name: &str,
        value_head_count: NonZeroU32,
    ) -> CudaDeviceRegion {
        let region = self.fixed_cursor.region_of_elements(
            &[value_head_count.get()],
            size_of::<f64>(),
            FIXED_REGION_ALIGNMENT,
        );

        self.weight_uploads.push(WeightUpload {
            region,
            source: WeightUploadSource::DeltaRuleDecayRates {
                a_log_tensor_name: a_log_tensor_name.to_owned(),
            },
        });

        region
    }

    fn f32_chunk_rows(&mut self, token_count: u32, value_head_count: u32) -> CudaDeviceRegion {
        self.fixed_cursor.region_of_elements(
            &[
                token_count,
                value_head_count,
                self.token_granularity.tokens_per_delta_rule_chunk.get(),
            ],
            size_of::<f32>(),
            FIXED_REGION_ALIGNMENT,
        )
    }

    fn f32_elements(&mut self, dimensions: &[u32]) -> CudaDeviceRegion {
        self.fixed_cursor
            .region_of_elements(dimensions, size_of::<f32>(), FIXED_REGION_ALIGNMENT)
    }

    fn f64_elements(&mut self, dimensions: &[u32]) -> CudaDeviceRegion {
        self.fixed_cursor
            .region_of_elements(dimensions, size_of::<f64>(), FIXED_REGION_ALIGNMENT)
    }

    fn fp8_e4m3_projection_pieces<const PIECE_COUNT: usize>(
        &mut self,
        Fp8E4m3ProjectionWeights { tensor_names, .. }: &Fp8E4m3ProjectionWeights,
        input_width: NonZeroU32,
        piece_row_ranges: [Vec<RowRange>; PIECE_COUNT],
    ) -> CudaFp8E4m3ProjectionWeights<PIECE_COUNT> {
        self.widest_fp8_e4m3_input_column_count = self
            .widest_fp8_e4m3_input_column_count
            .max(input_width.get());

        CudaFp8E4m3ProjectionWeights {
            pieces: piece_row_ranges.map(|row_ranges| CudaFp8E4m3WeightRows {
                code_rows: self.tensor_rows(
                    &tensor_names.weight,
                    input_width,
                    row_ranges.clone(),
                    DeviceWeightFormat::StoredBytes,
                ),
                output_channel_scales: self.tensor_rows(
                    &tensor_names.weight_scale,
                    NonZeroU32::MIN,
                    row_ranges,
                    DeviceWeightFormat::F32,
                ),
            }),
        }
    }

    fn fp8_e4m3_row_ranges_of_whole_projection<'weights>(
        weights: &'weights Fp8E4m3ProjectionWeights,
        ProjectionLayout {
            shape: ProjectionShape { output_width, .. },
            ..
        }: &ProjectionLayout,
    ) -> Fp8E4m3WeightRowRanges<'weights> {
        Fp8E4m3WeightRowRanges {
            weights,
            row_ranges: vec![RowRange {
                first_row: 0,
                row_count: output_width.get(),
            }],
        }
    }

    fn fragments_per_recurrent_state(&mut self) -> u32 {
        self.fixed_cursor.checked_value(
            u32::try_from(self.recurrent_state_fragment_byte_counts.len()).ok(),
            CudaMemoryLayoutError::RecurrentStateFragmentCountExceedsU32,
        )
    }

    fn gated_attention_input_projections(
        &mut self,
        attention @ FullAttentionLayout {
            query_projection,
            key_projection,
            value_projection,
            ..
        }: &FullAttentionLayout,
        heads: &AttentionHeadsLayout,
    ) -> CudaGatedAttentionInputProjections {
        if [query_projection, key_projection, value_projection]
            .into_iter()
            .all(Self::is_unadapted_unquantized)
        {
            let [query_row_ranges, gate_row_ranges] =
                self.checked_query_and_gate_piece_row_ranges(query_projection, heads);
            let whole_rows = |ProjectionLayout {
                                  weights,
                                  shape: ProjectionShape { output_width, .. },
                              }: &ProjectionLayout| TensorRowRanges {
                tensor_name: weights.checkpoint_name().to_owned(),
                row_ranges: vec![RowRange {
                    first_row: 0,
                    row_count: output_width.get(),
                }],
            };
            let query_tensor_name = query_projection.weights.checkpoint_name();

            CudaGatedAttentionInputProjections::Bf16Fused {
                weight: self
                    .concatenated_tensor_rows(
                        vec![
                            TensorRowRanges {
                                tensor_name: query_tensor_name.to_owned(),
                                row_ranges: query_row_ranges,
                            },
                            TensorRowRanges {
                                tensor_name: query_tensor_name.to_owned(),
                                row_ranges: gate_row_ranges,
                            },
                            whole_rows(key_projection),
                            whole_rows(value_projection),
                        ],
                        query_projection.shape.input_width.columns(),
                        DeviceWeightFormat::Bf16,
                    )
                    .region,
            }
        } else if let [
            ProjectionWeights::Fp8E4m3PerOutputChannel(query_weights),
            ProjectionWeights::Fp8E4m3PerOutputChannel(key_weights),
            ProjectionWeights::Fp8E4m3PerOutputChannel(value_weights),
        ] = [
            &query_projection.weights,
            &key_projection.weights,
            &value_projection.weights,
        ] {
            let [query_row_ranges, gate_row_ranges] =
                self.checked_query_and_gate_piece_row_ranges(query_projection, heads);

            CudaGatedAttentionInputProjections::Fp8E4m3Fused {
                weight: self.concatenated_fp8_e4m3_weight_rows(
                    &[
                        Fp8E4m3WeightRowRanges {
                            weights: query_weights,
                            row_ranges: query_row_ranges,
                        },
                        Fp8E4m3WeightRowRanges {
                            weights: query_weights,
                            row_ranges: gate_row_ranges,
                        },
                        Self::fp8_e4m3_row_ranges_of_whole_projection(key_weights, key_projection),
                        Self::fp8_e4m3_row_ranges_of_whole_projection(
                            value_weights,
                            value_projection,
                        ),
                    ],
                    query_projection.shape.input_width.columns(),
                ),
            }
        } else {
            let query_and_gate = self.query_and_gate_weights(attention, heads);

            CudaGatedAttentionInputProjections::Separate(Box::new(
                self.separate_attention_input_projections(attention, query_and_gate),
            ))
        }
    }

    fn hybrid_stack_regions(
        &mut self,
        HybridStackLayout { delta_net, layers }: &HybridStackLayout,
        attention_heads: &AttentionHeadsLayout,
        kv_cache_element: CudaKvCacheElement,
        key_or_value_slice_byte_count: usize,
        width: NonZeroU32,
        token_budget: u32,
    ) -> CudaHybridStackRegions<UnplacedLayerKeyOrValueSliceOfEveryKvPage> {
        let delta_rule_heads = &delta_net.heads;
        let widths = self.delta_net_widths(delta_rule_heads);
        let fragment_byte_counts = self.delta_net_state_fragment_byte_counts(delta_net, widths);
        let layers = layers
            .iter()
            .map(|layer| {
                self.layer_regions(layer, width, &|builder, token_mixer| match token_mixer {
                    HybridTokenMixerLayout::GatedDeltaNet(layer_delta_net) => {
                        CudaHybridTokenMixerRegions::GatedDeltaNet {
                            layout: Box::new(layer_delta_net.clone()),
                            weights: builder.delta_net_weight_regions(
                                layer_delta_net,
                                delta_net,
                                widths,
                            ),
                            state_fragments: builder.next_recurrent_state_fragments(
                                fragment_byte_counts,
                                delta_rule_heads,
                            ),
                        }
                    }
                    HybridTokenMixerLayout::GatedFullAttention(attention) => {
                        CudaHybridTokenMixerRegions::GatedFullAttention {
                            layout: Box::new(attention.clone()),
                            input_projections: builder
                                .gated_attention_input_projections(attention, attention_heads),
                            weights: Box::new(
                                builder.attention_weight_regions(attention, attention_heads),
                            ),
                            cache: {
                                let scales =
                                    builder.kv_cache_scale_regions(kv_cache_element, attention);

                                builder.next_key_value_slices(key_or_value_slice_byte_count, scales)
                            },
                        }
                    }
                })
            })
            .collect();

        CudaHybridStackRegions {
            delta_net: Box::new(CudaDeltaNetRegions {
                layout: *delta_net,
                widths,
                query_scale: delta_rule_heads.query_scale(),
                workspace: self.delta_net_workspace_regions(delta_rule_heads, widths, token_budget),
            }),
            layers,
        }
    }

    const fn is_unadapted_unquantized(ProjectionLayout { weights, .. }: &ProjectionLayout) -> bool {
        matches!(
            weights,
            ProjectionWeights::Unquantized(UnquantizedProjectionWeights {
                adaptation: ProjectionAdaptation::Unadapted,
                ..
            })
        )
    }

    fn kernel_cache_element_byte_count(
        &mut self,
        declared_dtype: SafetensorsDtype,
        kernel_dtype: DenseFloatDtype,
        unsupported_error: CudaMemoryLayoutError,
    ) -> usize {
        if declared_dtype != kernel_dtype.dtype().safetensors_dtype() {
            self.fixed_cursor.reject(unsupported_error);
        }

        DeviceWeightFormat::of_checkpoint_dtype(kernel_dtype).element_byte_count()
    }

    fn key_or_value_slice_byte_count(
        &mut self,
        CudaAttentionRegions {
            layout:
                AttentionLayout {
                    heads:
                        AttentionHeadsLayout {
                            key_value_head_count,
                            head_dimension,
                            ..
                        },
                    ..
                },
            kv_cache_element,
            ..
        }: &CudaAttentionRegions,
    ) -> usize {
        self.fixed_cursor.checked_byte_count_of_elements(
            &[
                self.token_granularity.tokens_per_kv_page.get(),
                key_value_head_count.get(),
                head_dimension.get(),
            ],
            kv_cache_element.element_byte_count(),
        )
    }

    fn kv_cache_element(&mut self, declared_dtype: SafetensorsDtype) -> CudaKvCacheElement {
        match declared_dtype {
            SafetensorsDtype::Bf16 => CudaKvCacheElement::Bf16,
            SafetensorsDtype::F8E4m3 => CudaKvCacheElement::Fp8E4m3,
            SafetensorsDtype::F32 | SafetensorsDtype::U8 => {
                self.fixed_cursor
                    .reject(CudaMemoryLayoutError::KvCacheDtypeUnsupported { declared_dtype });

                CudaKvCacheElement::Bf16
            }
        }
    }

    fn kv_cache_scale_regions(
        &mut self,
        kv_cache_element: CudaKvCacheElement,
        FullAttentionLayout {
            key_projection,
            kv_cache_scale_tensors,
            ..
        }: &FullAttentionLayout,
    ) -> CudaKvCacheScaleRegions {
        match kv_cache_scale_tensors {
            KvCacheScaleTensors::Absent => match kv_cache_element {
                CudaKvCacheElement::Bf16 => CudaKvCacheScaleRegions::UnscaledBf16,
                CudaKvCacheElement::Fp8E4m3 => {
                    self.fixed_cursor.reject(
                        CudaMemoryLayoutError::Fp8E4m3KvCacheWithoutScaleTensors {
                            key_projection_name: key_projection
                                .weights
                                .checkpoint_name()
                                .to_owned(),
                        },
                    );

                    CudaKvCacheScaleRegions::UnscaledBf16
                }
            },
            KvCacheScaleTensors::Static {
                key_scale_tensor_name,
                value_scale_tensor_name,
            } => match kv_cache_element {
                CudaKvCacheElement::Bf16 => {
                    self.fixed_cursor.reject(
                        CudaMemoryLayoutError::KvCacheScaleTensorsForBf16KvCache {
                            key_scale_tensor_name: key_scale_tensor_name.clone(),
                        },
                    );

                    CudaKvCacheScaleRegions::UnscaledBf16
                }
                CudaKvCacheElement::Fp8E4m3 => CudaKvCacheScaleRegions::StaticallyScaledFp8E4m3 {
                    key_scale: self.scalar_region_converted_to_f32(key_scale_tensor_name),
                    value_scale: self.scalar_region_converted_to_f32(value_scale_tensor_name),
                },
            },
        }
    }

    fn layer_regions<TTokenMixerLayout, TTokenMixerRegions>(
        &mut self,
        DecoderLayerLayout {
            input_norm,
            token_mixer,
            post_attention_norm,
            mlp,
        }: &DecoderLayerLayout<TTokenMixerLayout>,
        width: NonZeroU32,
        token_mixer_regions: &dyn Fn(&mut Self, &TTokenMixerLayout) -> TTokenMixerRegions,
    ) -> CudaLayerRegions<TTokenMixerRegions> {
        CudaLayerRegions {
            input_norm: self.rms_norm_regions(input_norm, width),
            token_mixer: token_mixer_regions(self, token_mixer),
            post_attention_norm: self.rms_norm_regions(post_attention_norm, width),
            mlp: match mlp {
                MlpLayout::MixtureOfExperts(mixture_of_experts) => {
                    CudaMlpRegions::MixtureOfExperts(Box::new(
                        self.mixture_of_experts_regions(mixture_of_experts),
                    ))
                }
                MlpLayout::Swiglu(swiglu) => {
                    CudaMlpRegions::Swiglu(Box::new(self.swiglu_mlp_regions(swiglu)))
                }
            },
        }
    }

    fn mixture_of_experts_regions(
        &mut self,
        MixtureOfExpertsLayout {
            router_tensor_name,
            experts_per_token,
            expert_widths,
            experts,
            shared_expert,
            shared_expert_gate_tensor_name,
        }: &MixtureOfExpertsLayout,
    ) -> CudaMixtureOfExpertsRegions {
        let expert_gate_or_up_shape = expert_widths.gate_or_up_shape();
        let expert_down_shape = expert_widths.down_shape();
        let hidden_width = expert_widths.hidden.columns();
        let expert_intermediate_width = expert_widths.intermediate.columns();
        let expert_count = self.fixed_cursor.checked_nonzero(
            u32::try_from(experts.len()).ok().and_then(NonZeroU32::new),
            CudaMemoryLayoutError::ExpertCountNotNonZeroU32,
        );
        let whole_rows = |row_count: NonZeroU32| {
            vec![RowRange {
                first_row: 0,
                row_count: row_count.get(),
            }]
        };
        let routed_and_shared_experts: Vec<Nvfp4SwigluExpert> = experts
            .iter()
            .cloned()
            .chain([self.nvfp4_shared_expert(
                shared_expert,
                expert_gate_or_up_shape,
                expert_down_shape,
            )])
            .collect();
        let ConcatenatedRowsRegion {
            region: router_and_shared_expert_gate,
            row_count: routed_and_shared_expert_row_count,
        } = self.concatenated_tensor_rows(
            vec![
                TensorRowRanges {
                    tensor_name: router_tensor_name.clone(),
                    row_ranges: whole_rows(expert_count),
                },
                TensorRowRanges {
                    tensor_name: shared_expert_gate_tensor_name.clone(),
                    row_ranges: whole_rows(NonZeroU32::MIN),
                },
            ],
            hidden_width,
            DeviceWeightFormat::Bf16,
        );
        let routed_and_shared_expert_count = self.fixed_cursor.checked_nonzero(
            NonZeroU32::new(routed_and_shared_expert_row_count),
            CudaMemoryLayoutError::WidthOverflow,
        );
        let routed_and_shared_experts_per_token = self.fixed_cursor.checked_nonzero(
            experts_per_token.checked_add(1),
            CudaMemoryLayoutError::WidthOverflow,
        );

        let hidden_row_bytes = self.nvfp4_expert_input_row_bytes(expert_widths.hidden);
        let intermediate_row_bytes = self.nvfp4_expert_input_row_bytes(expert_widths.intermediate);
        let expert_gate_and_up_width = self.fixed_cursor.checked_nonzero(
            expert_intermediate_width.checked_add(expert_intermediate_width.get()),
            CudaMemoryLayoutError::WidthOverflow,
        );

        self.reserve_nvfp4_input_row_bytes(hidden_row_bytes);
        self.widest_mixture_of_experts =
            self.widest_mixture_of_experts
                .widest(MixtureOfExpertsWidths {
                    routed_and_shared_expert_count: routed_and_shared_expert_count.get(),
                    routed_and_shared_experts_per_token: routed_and_shared_experts_per_token.get(),
                    expert_down_input_row_bytes: Some(intermediate_row_bytes),
                    expert_gate_and_up_width: expert_gate_and_up_width.get(),
                });

        let expert_input_global_scales =
            self.nvfp4_expert_input_global_scales(&routed_and_shared_experts);

        CudaMixtureOfExpertsRegions {
            router_and_shared_expert_gate,
            routed_expert_count: expert_count,
            routed_experts_per_token: *experts_per_token,
            routed_and_shared_expert_count,
            routed_and_shared_experts_per_token,
            expert_widths: *expert_widths,
            expert_gate_and_up_projections: self.nvfp4_expert_weight_regions(
                &routed_and_shared_experts,
                |Nvfp4SwigluExpert { gate, up, .. }| vec![gate, up],
                expert_intermediate_width,
                expert_gate_and_up_width,
                hidden_row_bytes,
            ),
            expert_down_projections: self.nvfp4_expert_weight_regions(
                &routed_and_shared_experts,
                |Nvfp4SwigluExpert { down, .. }| vec![down],
                hidden_width,
                hidden_width,
                intermediate_row_bytes,
            ),
            expert_input_global_scales,
        }
    }

    fn mixture_of_experts_workspace_regions(
        &mut self,
        tokens: u32,
        hidden_width: u32,
    ) -> CudaMixtureOfExpertsWorkspaceRegions {
        let MixtureOfExpertsWidths {
            routed_and_shared_expert_count,
            routed_and_shared_experts_per_token,
            expert_down_input_row_bytes,
            expert_gate_and_up_width,
        } = self.widest_mixture_of_experts;
        let expert_down_input_packed_byte_count =
            expert_down_input_row_bytes.map_or(0, |row_bytes| row_bytes.packed_byte_count().get());
        let expert_down_input_block_scale_byte_count = expert_down_input_row_bytes
            .map_or(0, |row_bytes| row_bytes.block_scale_byte_count().get());
        let routes_experts = routed_and_shared_experts_per_token != 0;
        let routed_tokens = if routes_experts { tokens } else { 0 };
        let assignments = self
            .fixed_cursor
            .checked_width(tokens.checked_mul(routed_and_shared_experts_per_token));
        let max_tile_count = self
            .fixed_cursor
            .checked_width(assignments.checked_add(routed_and_shared_expert_count));
        let f32_elements = |Self { fixed_cursor, .. }: &mut Self, element_counts: &[u32]| {
            fixed_cursor.region_of_elements(
                element_counts,
                size_of::<f32>(),
                FIXED_REGION_ALIGNMENT,
            )
        };

        CudaMixtureOfExpertsWorkspaceRegions {
            router_and_shared_expert_gate_logits: f32_elements(
                self,
                &[routed_tokens, routed_and_shared_expert_count],
            ),
            token_experts: self.u32_elements(assignments),
            token_expert_routing_weights: f32_elements(self, &[assignments]),
            grouped_row_token_indices: self.u32_elements(assignments),
            assignment_grouped_row_indices: self.u32_elements(assignments),
            tile_experts: self.u32_elements(max_tile_count),
            tile_first_rows: self.u32_elements(max_tile_count),
            tile_row_counts: self.u32_elements(max_tile_count),
            tile_count: self.u32_elements(u32::from(routes_experts)),
            expert_gate_and_up_outputs: self
                .bf16_activations(assignments, expert_gate_and_up_width),
            expert_down_inputs: CudaNvfp4InputRegions {
                packed_code_rows: self.fixed_cursor.region_of_elements(
                    &[assignments, expert_down_input_packed_byte_count],
                    size_of::<u8>(),
                    FIXED_REGION_ALIGNMENT,
                ),
                block_scale_rows: self.fixed_cursor.region_of_elements(
                    &[assignments, expert_down_input_block_scale_byte_count],
                    size_of::<u8>(),
                    FIXED_REGION_ALIGNMENT,
                ),
            },
            expert_outputs: self.bf16_activations(assignments, hidden_width),
        }
    }

    fn mlp_intermediate_regions(
        &mut self,
        tokens: u32,
        intermediate_width: u32,
    ) -> CudaMlpIntermediateRegions {
        let separate_gate = self.bf16_activations(tokens, intermediate_width);
        let separate_up = self.fixed_cursor.region_of_elements(
            &[tokens, intermediate_width],
            size_of::<u16>(),
            size_of::<u16>(),
        );

        CudaMlpIntermediateRegions {
            gate_and_up: CudaDeviceRegion {
                device_pointer: separate_gate.device_pointer,
                byte_count: separate_gate
                    .byte_count
                    .saturating_add(separate_up.byte_count),
            },
            separate_gate,
            separate_up,
            swiglu: self.bf16_activations(tokens, intermediate_width),
        }
    }

    fn next_key_value_slices(
        &mut self,
        slice_byte_count: usize,
        scales: CudaKvCacheScaleRegions,
    ) -> CudaKeyValueRegions<UnplacedLayerKeyOrValueSliceOfEveryKvPage> {
        let keys_offset_in_kv_page = self.bytes_per_kv_page;
        let unit_bytes = u64::try_from(slice_byte_count).ok();
        let values_offset_in_kv_page = self.fixed_cursor.checked_byte_count(
            unit_bytes.and_then(|unit_bytes| keys_offset_in_kv_page.checked_add(unit_bytes)),
        );

        self.bytes_per_kv_page = self.fixed_cursor.checked_byte_count(
            unit_bytes.and_then(|unit_bytes| values_offset_in_kv_page.checked_add(unit_bytes)),
        );

        CudaKeyValueRegions {
            keys: UnplacedLayerKeyOrValueSliceOfEveryKvPage {
                slice_byte_count,
                byte_offset_in_kv_page: keys_offset_in_kv_page,
            },
            values: UnplacedLayerKeyOrValueSliceOfEveryKvPage {
                slice_byte_count,
                byte_offset_in_kv_page: values_offset_in_kv_page,
            },
            scales,
        }
    }

    fn next_recurrent_state_fragments(
        &mut self,
        DeltaNetStateFragmentByteCounts {
            convolution: convolution_byte_count,
            delta_rule_head: delta_rule_head_byte_count,
            open_chunk_rows: open_chunk_rows_byte_count,
            open_chunk_keys: open_chunk_key_byte_count,
        }: DeltaNetStateFragmentByteCounts,
        &DeltaRuleHeadsLayout {
            query_key_head_count,
            value_head_count,
            ..
        }: &DeltaRuleHeadsLayout,
    ) -> CudaRecurrentStateFragmentIndices {
        let convolution = self.fixed_cursor.checked_value(
            u32::try_from(self.recurrent_state_fragment_byte_counts.len()).ok(),
            CudaMemoryLayoutError::RecurrentStateFragmentCountExceedsU32,
        );
        let first_delta_rule_head = convolution.saturating_add(1);
        let first_open_chunk_rows = first_delta_rule_head.saturating_add(value_head_count.get());

        self.recurrent_state_fragment_byte_counts.extend(
            iter::once(convolution_byte_count)
                .chain((0..value_head_count.get()).map(|_| delta_rule_head_byte_count))
                .chain((0..value_head_count.get()).map(|_| open_chunk_rows_byte_count))
                .chain((0..query_key_head_count.get()).map(|_| open_chunk_key_byte_count)),
        );

        CudaRecurrentStateFragmentIndices {
            convolution,
            first_delta_rule_head,
            first_open_chunk_rows,
            first_open_chunk_keys: first_open_chunk_rows.saturating_add(value_head_count.get()),
        }
    }

    fn norm_scales(
        &mut self,
        RmsNormLayout {
            weight_tensor_name,
            weight_form,
            ..
        }: &RmsNormLayout,
        width: NonZeroU32,
    ) -> CudaDeviceRegion {
        let region = self.fixed_cursor.region_of_elements(
            &[width.get()],
            size_of::<f32>(),
            FIXED_REGION_ALIGNMENT,
        );

        self.weight_uploads.push(WeightUpload {
            region,
            source: WeightUploadSource::NormScales {
                tensor_name: weight_tensor_name.clone(),
                weight_form: *weight_form,
            },
        });

        region
    }

    fn nvfp4_accumulator_scales(
        &mut self,
        projections: Vec<Nvfp4ProjectionWeights>,
    ) -> CudaDeviceRegion {
        let projection_count = self
            .fixed_cursor
            .checked_width(u32::try_from(projections.len()).ok());
        let region = self.fixed_cursor.region_of_elements(
            &[projection_count],
            size_of::<f32>(),
            FIXED_REGION_ALIGNMENT,
        );

        self.weight_uploads.push(WeightUpload {
            region,
            source: WeightUploadSource::Nvfp4AccumulatorScales { projections },
        });

        region
    }

    fn nvfp4_expert_input_global_scales(
        &mut self,
        routed_and_shared_experts: &[Nvfp4SwigluExpert],
    ) -> CudaNvfp4ExpertInputGlobalScaleRegions {
        CudaNvfp4ExpertInputGlobalScaleRegions {
            gate_and_up: self.nvfp4_input_global_scales(vec![
                routed_and_shared_experts
                    .iter()
                    .flat_map(|Nvfp4SwigluExpert { gate, up, .. }| [gate.clone(), up.clone()])
                    .collect(),
            ]),
            down_per_expert: self.nvfp4_input_global_scales(
                routed_and_shared_experts
                    .iter()
                    .map(|Nvfp4SwigluExpert { down, .. }| vec![down.clone()])
                    .collect(),
            ),
        }
    }

    fn nvfp4_expert_input_row_bytes(&mut self, input_width: ProjectionInputWidth) -> Nvfp4RowBytes {
        input_width.nvfp4_row_bytes().unwrap_or_else(|| {
            self.fixed_cursor
                .reject(CudaMemoryLayoutError::Nvfp4ExpertInputNotWholeBlocks {
                    input_width: input_width.columns().get(),
                    block_element_count: Nvfp4RowBytes::block_element_count().get(),
                });

            Nvfp4RowBytes::of_one_block()
        })
    }

    fn nvfp4_expert_weight_regions(
        &mut self,
        experts: &[Nvfp4SwigluExpert],
        projections_of_expert: fn(&Nvfp4SwigluExpert) -> Vec<&Nvfp4ProjectionWeights>,
        output_columns_per_accumulator_scale: NonZeroU32,
        output_column_count: NonZeroU32,
        input_row_bytes: Nvfp4RowBytes,
    ) -> CudaNvfp4ExpertWeightRegions {
        let packed_byte_count = input_row_bytes.packed_byte_count();
        let block_scale_byte_count = input_row_bytes.block_scale_byte_count();
        let rows = vec![RowRange {
            first_row: 0,
            row_count: output_columns_per_accumulator_scale.get(),
        }];
        let projections: Vec<&Nvfp4ProjectionWeights> =
            experts.iter().flat_map(projections_of_expert).collect();

        CudaNvfp4ExpertWeightRegions {
            packed_rows: self
                .concatenated_tensor_rows(
                    projections
                        .iter()
                        .map(
                            |Nvfp4ProjectionWeights { tensor_names, .. }| TensorRowRanges {
                                tensor_name: tensor_names.packed.clone(),
                                row_ranges: rows.clone(),
                            },
                        )
                        .collect(),
                    packed_byte_count,
                    DeviceWeightFormat::StoredBytes,
                )
                .region,
            block_scale_rows: self
                .concatenated_tensor_rows(
                    projections
                        .iter()
                        .map(
                            |Nvfp4ProjectionWeights { tensor_names, .. }| TensorRowRanges {
                                tensor_name: tensor_names.block_scale.clone(),
                                row_ranges: rows.clone(),
                            },
                        )
                        .collect(),
                    block_scale_byte_count,
                    DeviceWeightFormat::StoredBytes,
                )
                .region,
            accumulator_scales: self
                .nvfp4_accumulator_scales(projections.into_iter().cloned().collect()),
            output_column_count,
            output_columns_per_accumulator_scale,
            input_row_bytes,
        }
    }

    fn nvfp4_fused_gate_and_up(
        &mut self,
        gate_and_up_weights @ [gate_weights, up_weights]: [&Nvfp4ProjectionWeights; 2],
        [
            ProjectionShape {
                input_width,
                output_width: gate_width,
            },
            ProjectionShape {
                output_width: up_width,
                ..
            },
        ]: [ProjectionShape; 2],
        input_global_scale: CudaDeviceRegion,
    ) -> CudaMlpGateAndUpWeights {
        let row_bytes = self.nvfp4_projection_row_bytes(gate_weights, input_width);
        let row_ranges_of = |tensor_name_of: fn(&Nvfp4ProjectionWeights) -> &String| {
            vec![
                TensorRowRanges {
                    tensor_name: tensor_name_of(gate_weights).clone(),
                    row_ranges: vec![RowRange {
                        first_row: 0,
                        row_count: gate_width.get(),
                    }],
                },
                TensorRowRanges {
                    tensor_name: tensor_name_of(up_weights).clone(),
                    row_ranges: vec![RowRange {
                        first_row: 0,
                        row_count: up_width.get(),
                    }],
                },
            ]
        };

        self.reserve_nvfp4_input_row_bytes(row_bytes);

        CudaMlpGateAndUpWeights::Fused {
            weights: CudaMlpFusedGateAndUpWeights::Nvfp4 {
                rows: CudaNvfp4WeightRows {
                    packed_rows: self
                        .concatenated_tensor_rows(
                            row_ranges_of(|Nvfp4ProjectionWeights { tensor_names, .. }| {
                                &tensor_names.packed
                            }),
                            row_bytes.packed_byte_count(),
                            DeviceWeightFormat::StoredBytes,
                        )
                        .region,
                    block_scale_rows: self
                        .concatenated_tensor_rows(
                            row_ranges_of(|Nvfp4ProjectionWeights { tensor_names, .. }| {
                                &tensor_names.block_scale
                            }),
                            row_bytes.block_scale_byte_count(),
                            DeviceWeightFormat::StoredBytes,
                        )
                        .region,
                },
                input_global_scale,
                accumulator_scales: self
                    .nvfp4_accumulator_scales(gate_and_up_weights.into_iter().cloned().collect()),
                input_row_bytes: row_bytes,
            },
            output_column_count: self.fixed_cursor.checked_nonzero(
                gate_width.checked_add(up_width.get()),
                CudaMemoryLayoutError::WidthOverflow,
            ),
        }
    }

    fn nvfp4_input_global_scale(
        &mut self,
        projections_sharing_the_input: &[&ProjectionLayout],
    ) -> CudaDeviceRegion {
        let nvfp4_projections = projections_sharing_the_input
            .iter()
            .filter_map(|ProjectionLayout { weights, .. }| match weights {
                ProjectionWeights::Nvfp4(nvfp4_weights) => Some(nvfp4_weights.clone()),
                ProjectionWeights::Fp8E4m3PerOutputChannel(_)
                | ProjectionWeights::Unquantized(_) => None,
            })
            .collect::<Vec<Nvfp4ProjectionWeights>>();
        let input_global_scale_tensor_names = nvfp4_projections
            .iter()
            .map(|Nvfp4ProjectionWeights { tensor_names, .. }| {
                tensor_names.input_global_scale.clone()
            })
            .collect::<Vec<String>>();

        if let Some(&region) = self
            .nvfp4_input_global_scales_by_tensor_names
            .get(&input_global_scale_tensor_names)
        {
            region
        } else {
            let region = self.nvfp4_input_global_scales(vec![nvfp4_projections]);

            self.nvfp4_input_global_scales_by_tensor_names
                .insert(input_global_scale_tensor_names, region);

            region
        }
    }

    fn nvfp4_input_global_scales(
        &mut self,
        projections_by_shared_input: Vec<Vec<Nvfp4ProjectionWeights>>,
    ) -> CudaDeviceRegion {
        let group_count = self
            .fixed_cursor
            .checked_width(u32::try_from(projections_by_shared_input.len()).ok());
        let region = self.fixed_cursor.region_of_elements(
            &[group_count],
            size_of::<Nvfp4InputGlobalScale>(),
            FIXED_REGION_ALIGNMENT,
        );

        self.weight_uploads.push(WeightUpload {
            region,
            source: WeightUploadSource::Nvfp4InputGlobalScales {
                projections_by_shared_input,
            },
        });

        region
    }

    fn nvfp4_projection_pieces<const PIECE_COUNT: usize>(
        &mut self,
        nvfp4_weights: &Nvfp4ProjectionWeights,
        input_width: ProjectionInputWidth,
        piece_row_ranges: [Vec<RowRange>; PIECE_COUNT],
        input_global_scale: CudaDeviceRegion,
    ) -> CudaNvfp4ProjectionWeights<PIECE_COUNT> {
        let row_bytes = self.nvfp4_projection_row_bytes(nvfp4_weights, input_width);
        let accumulator_scale = self.nvfp4_accumulator_scales(vec![nvfp4_weights.clone()]);

        self.reserve_nvfp4_input_row_bytes(row_bytes);

        CudaNvfp4ProjectionWeights {
            pieces: piece_row_ranges.map(|row_ranges| CudaNvfp4WeightRows {
                packed_rows: self.tensor_rows(
                    &nvfp4_weights.tensor_names.packed,
                    row_bytes.packed_byte_count(),
                    row_ranges.clone(),
                    DeviceWeightFormat::StoredBytes,
                ),
                block_scale_rows: self.tensor_rows(
                    &nvfp4_weights.tensor_names.block_scale,
                    row_bytes.block_scale_byte_count(),
                    row_ranges,
                    DeviceWeightFormat::StoredBytes,
                ),
            }),
            input_global_scale,
            accumulator_scale,
            input_row_bytes: row_bytes,
        }
    }

    fn nvfp4_projection_row_bytes(
        &mut self,
        Nvfp4ProjectionWeights { module_name, .. }: &Nvfp4ProjectionWeights,
        input_width: ProjectionInputWidth,
    ) -> Nvfp4RowBytes {
        input_width.nvfp4_row_bytes().unwrap_or_else(|| {
            self.fixed_cursor
                .reject(CudaMemoryLayoutError::Nvfp4ProjectionInputNotWholeBlocks {
                    module_name: module_name.clone(),
                    input_width: input_width.columns().get(),
                    block_element_count: Nvfp4RowBytes::block_element_count().get(),
                });

            Nvfp4RowBytes::of_one_block()
        })
    }

    fn nvfp4_shared_expert(
        &mut self,
        SwigluMlpLayout { gate, up, down }: &SwigluMlpLayout,
        expert_gate_or_up_shape: ProjectionShape,
        expert_down_shape: ProjectionShape,
    ) -> Nvfp4SwigluExpert {
        Nvfp4SwigluExpert {
            gate: self.nvfp4_shared_expert_projection(gate, expert_gate_or_up_shape),
            up: self.nvfp4_shared_expert_projection(up, expert_gate_or_up_shape),
            down: self.nvfp4_shared_expert_projection(down, expert_down_shape),
        }
    }

    fn nvfp4_shared_expert_projection(
        &mut self,
        ProjectionLayout { weights, shape }: &ProjectionLayout,
        expert_shape: ProjectionShape,
    ) -> Nvfp4ProjectionWeights {
        if *shape != expert_shape {
            self.fixed_cursor
                .reject(CudaMemoryLayoutError::SharedExpertShapeDiffersFromExperts {
                    projection_name: weights.checkpoint_name().to_owned(),
                    input_width: shape.input_width.columns().get(),
                    output_width: shape.output_width.get(),
                    expert_input_width: expert_shape.input_width.columns().get(),
                    expert_output_width: expert_shape.output_width.get(),
                });
        }

        match weights {
            ProjectionWeights::Nvfp4(nvfp4_weights) => nvfp4_weights.clone(),
            ProjectionWeights::Fp8E4m3PerOutputChannel(_) | ProjectionWeights::Unquantized(_) => {
                let projection_name = weights.checkpoint_name().to_owned();

                self.fixed_cursor
                    .reject(CudaMemoryLayoutError::SharedExpertProjectionNotNvfp4 {
                        projection_name: projection_name.clone(),
                    });

                Nvfp4ProjectionWeights::of_module(
                    projection_name,
                    Nvfp4WeightGlobalScaleForm::F32OneElement,
                )
            }
        }
    }

    fn projection(
        &mut self,
        projection: &ProjectionLayout,
        projections_sharing_the_input: &[&ProjectionLayout],
    ) -> CudaProjectionWeights<1> {
        self.projection_pieces(
            projection,
            [vec![RowRange {
                first_row: 0,
                row_count: projection.shape.output_width.get(),
            }]],
            projections_sharing_the_input,
        )
    }

    fn projection_pieces<const PIECE_COUNT: usize>(
        &mut self,
        ProjectionLayout {
            weights,
            shape: ProjectionShape { input_width, .. },
        }: &ProjectionLayout,
        piece_row_ranges: [Vec<RowRange>; PIECE_COUNT],
        projections_sharing_the_input: &[&ProjectionLayout],
    ) -> CudaProjectionWeights<PIECE_COUNT> {
        match weights {
            ProjectionWeights::Fp8E4m3PerOutputChannel(fp8_e4m3_weights) => {
                CudaProjectionWeights::Fp8E4m3(self.fp8_e4m3_projection_pieces(
                    fp8_e4m3_weights,
                    input_width.columns(),
                    piece_row_ranges,
                ))
            }
            ProjectionWeights::Nvfp4(nvfp4_weights) => {
                let input_global_scale =
                    self.nvfp4_input_global_scale(projections_sharing_the_input);

                CudaProjectionWeights::Nvfp4(self.nvfp4_projection_pieces(
                    nvfp4_weights,
                    *input_width,
                    piece_row_ranges,
                    input_global_scale,
                ))
            }
            ProjectionWeights::Unquantized(UnquantizedProjectionWeights {
                tensor_name,
                adaptation,
            }) => CudaProjectionWeights::Bf16(self.bf16_projection_pieces(
                tensor_name,
                adaptation,
                input_width.columns(),
                piece_row_ranges,
            )),
        }
    }

    fn query_and_gate_weights(
        &mut self,
        FullAttentionLayout {
            query_projection,
            key_projection,
            value_projection,
            ..
        }: &FullAttentionLayout,
        heads: &AttentionHeadsLayout,
    ) -> CudaProjectionWeights<2> {
        let piece_row_ranges =
            self.checked_query_and_gate_piece_row_ranges(query_projection, heads);

        self.projection_pieces(
            query_projection,
            piece_row_ranges,
            &[query_projection, key_projection, value_projection],
        )
    }

    fn readout_instruction_regions(
        &mut self,
        instruction: &ReadoutInstruction,
        chunk_row_capacity: NonZeroU32,
    ) -> CudaReadoutInstructionRegions {
        let output_width = instruction.output_width();
        let output_rows = self.fixed_cursor.region_of_elements(
            &[chunk_row_capacity.get(), output_width.get()],
            size_of::<f32>(),
            FIXED_REGION_ALIGNMENT,
        );

        match &instruction.operation {
            ReadoutOperation::Affine(ReadoutAffine {
                input,
                input_width,
                weight,
                bias,
            }) => {
                let weight =
                    self.readout_tensor_rows(weight, *input_width, DeviceWeightFormat::Bf16);
                let bias = match bias {
                    ReadoutBias::Rows(bias) => {
                        self.readout_tensor_rows(bias, NonZeroU32::MIN, DeviceWeightFormat::F32)
                    }
                    ReadoutBias::Zero => {
                        let region = self.fixed_cursor.region_of_elements(
                            &[output_width.get()],
                            size_of::<f32>(),
                            FIXED_REGION_ALIGNMENT,
                        );

                        self.weight_uploads.push(WeightUpload {
                            region,
                            source: WeightUploadSource::Zeros,
                        });

                        region
                    }
                };

                CudaReadoutInstructionRegions {
                    input: *input,
                    input_width: *input_width,
                    operation: CudaReadoutOperationRegions::Affine { weight, bias },
                    output_rows,
                    output_width,
                    output_disposition: instruction.disposition,
                }
            }
            ReadoutOperation::LayerNorm(ReadoutLayerNorm {
                input,
                weight,
                bias,
                epsilon,
            }) => CudaReadoutInstructionRegions {
                input: *input,
                input_width: weight.row_count,
                operation: CudaReadoutOperationRegions::LayerNorm {
                    weight: self.readout_tensor_rows(
                        weight,
                        NonZeroU32::MIN,
                        DeviceWeightFormat::F32,
                    ),
                    bias: self.readout_tensor_rows(bias, NonZeroU32::MIN, DeviceWeightFormat::F32),
                    epsilon: *epsilon,
                },
                output_rows,
                output_width,
                output_disposition: instruction.disposition,
            },
        }
    }

    fn readout_tensor_rows(
        &mut self,
        ReadoutTensorRows {
            tensor_name,
            first_row,
            row_count,
        }: &ReadoutTensorRows,
        row_width: NonZeroU32,
        device_format: DeviceWeightFormat,
    ) -> CudaDeviceRegion {
        self.tensor_rows(
            tensor_name,
            row_width,
            vec![RowRange {
                first_row: *first_row,
                row_count: row_count.get(),
            }],
            device_format,
        )
    }

    fn recurrent_state_fragment_address_table(
        &mut self,
        batch_row_capacity: NonZeroU32,
    ) -> CudaDeviceRegion {
        let fragment_count = self.fragments_per_recurrent_state();

        self.fixed_cursor.region_of_elements(
            &[batch_row_capacity.get(), fragment_count],
            size_of::<u64>(),
            FIXED_REGION_ALIGNMENT,
        )
    }

    const fn reserve_nvfp4_input_row_bytes(&mut self, row_bytes: Nvfp4RowBytes) {
        self.widest_nvfp4_input_row_bytes = Some(match self.widest_nvfp4_input_row_bytes {
            Some(widest) => widest.widest(row_bytes),
            None => row_bytes,
        });
    }

    fn scalar_region_converted_to_f32(&mut self, tensor_name: &str) -> CudaDeviceRegion {
        self.tensor_rows(
            tensor_name,
            NonZeroU32::MIN,
            vec![RowRange {
                first_row: 0,
                row_count: 1,
            }],
            DeviceWeightFormat::F32,
        )
    }

    fn separate_attention_input_projections<TQueryWeights>(
        &mut self,
        FullAttentionLayout {
            query_projection,
            key_projection,
            value_projection,
            ..
        }: &FullAttentionLayout,
        query: TQueryWeights,
    ) -> CudaSeparateAttentionInputProjections<TQueryWeights> {
        let projections_sharing_the_input = [query_projection, key_projection, value_projection];

        CudaSeparateAttentionInputProjections {
            projection_input_quantization: self
                .shared_input_quantization(&projections_sharing_the_input),
            query,
            key: self.projection(key_projection, &projections_sharing_the_input),
            value: self.projection(value_projection, &projections_sharing_the_input),
        }
    }

    fn shared_input_quantization(
        &mut self,
        projections_sharing_the_input: &[&ProjectionLayout],
    ) -> ProjectionInputQuantization {
        let input_quantizations = projections_sharing_the_input
            .iter()
            .map(|ProjectionLayout { weights, shape }| match weights {
                ProjectionWeights::Fp8E4m3PerOutputChannel(_) => {
                    ProjectionInputQuantization::Fp8E4m3
                }
                ProjectionWeights::Nvfp4(nvfp4_weights) => ProjectionInputQuantization::Nvfp4 {
                    input_global_scale: self
                        .nvfp4_input_global_scale(projections_sharing_the_input),
                    input_row_bytes: self
                        .nvfp4_projection_row_bytes(nvfp4_weights, shape.input_width),
                },
                ProjectionWeights::Unquantized(_) => ProjectionInputQuantization::Bf16,
            })
            .collect::<Vec<ProjectionInputQuantization>>();
        let quantized_inputs = input_quantizations
            .iter()
            .filter(|&&input_quantization| input_quantization != ProjectionInputQuantization::Bf16)
            .collect::<Vec<&ProjectionInputQuantization>>();

        match quantized_inputs.as_slice() {
            [] => ProjectionInputQuantization::Bf16,
            [first, rest @ ..] if rest.iter().all(|quantization| quantization == first) => **first,
            _ => {
                self.fixed_cursor
                    .reject(CudaMemoryLayoutError::SharedInputFormatsDiffer {
                        projection_names: projections_sharing_the_input
                            .iter()
                            .map(|ProjectionLayout { weights, .. }| {
                                weights.checkpoint_name().to_owned()
                            })
                            .collect(),
                        input_quantizations: input_quantizations.clone(),
                    });

                ProjectionInputQuantization::Bf16
            }
        }
    }

    fn step_metadata_regions(
        &mut self,
        tokens: u32,
        batch_rows: u32,
        mid_segment_snapshot_capacity: NonZeroU32,
    ) -> CudaStepMetadataRegions {
        let fragment_count = self.fragments_per_recurrent_state();
        let token_ids = self.u32_elements(tokens);
        let token_positions = self.u32_elements(tokens);
        let token_page_table_offsets = self.u32_elements(tokens);
        let readout_row_indices = self.u32_elements(tokens);
        let sequence_token_starts = self.u32_elements(batch_rows);
        let sequence_token_counts = self.u32_elements(batch_rows);
        let sequence_slots = self.u32_elements(batch_rows);
        let attention_query_tiles = self.fixed_cursor.region_of_elements(
            &[tokens],
            size_of::<AttentionQueryTile>(),
            FIXED_REGION_ALIGNMENT,
        );
        let delta_rule_chunks = self.fixed_cursor.region_of_elements(
            &[tokens],
            size_of::<SegmentChunk>(),
            FIXED_REGION_ALIGNMENT,
        );
        let convolution_token_chunks = self.fixed_cursor.region_of_elements(
            &[tokens],
            size_of::<SegmentChunk>(),
            FIXED_REGION_ALIGNMENT,
        );
        let sequence_mid_segment_snapshot_starts = self.u32_elements(batch_rows);
        let sequence_mid_segment_snapshot_counts = self.u32_elements(batch_rows);
        let mid_segment_snapshot_token_counts_in_segment =
            self.u32_elements(mid_segment_snapshot_capacity.get());
        let token_key_split_offsets = self.u32_elements(tokens);
        let mid_segment_snapshot_fragment_addresses = self.fixed_cursor.region_of_elements(
            &[mid_segment_snapshot_capacity.get(), fragment_count],
            size_of::<u64>(),
            FIXED_REGION_ALIGNMENT,
        );
        let span_byte_count =
            self.step_metadata_span_byte_count(token_ids, mid_segment_snapshot_fragment_addresses);
        let span_device_pointer = token_ids.device_pointer;
        let mut span_offset = |CudaDeviceRegion { device_pointer, .. }: CudaDeviceRegion| {
            self.fixed_cursor.checked_value(
                device_pointer
                    .checked_sub(span_device_pointer)
                    .and_then(|offset| usize::try_from(offset).ok()),
                CudaMemoryLayoutError::StepMetadataRegionOffsetExceedsUsize,
            )
        };
        let region_byte_offsets = CudaStepMetadataRegionByteOffsets {
            token_ids: span_offset(token_ids),
            token_positions: span_offset(token_positions),
            token_page_table_offsets: span_offset(token_page_table_offsets),
            readout_row_indices: span_offset(readout_row_indices),
            sequence_token_starts: span_offset(sequence_token_starts),
            sequence_token_counts: span_offset(sequence_token_counts),
            sequence_slots: span_offset(sequence_slots),
            attention_query_tiles: span_offset(attention_query_tiles),
            delta_rule_chunks: span_offset(delta_rule_chunks),
            convolution_token_chunks: span_offset(convolution_token_chunks),
            sequence_mid_segment_snapshot_starts: span_offset(sequence_mid_segment_snapshot_starts),
            sequence_mid_segment_snapshot_counts: span_offset(sequence_mid_segment_snapshot_counts),
            mid_segment_snapshot_token_counts_in_segment: span_offset(
                mid_segment_snapshot_token_counts_in_segment,
            ),
            mid_segment_snapshot_fragment_addresses: span_offset(
                mid_segment_snapshot_fragment_addresses,
            ),
            token_key_split_offsets: span_offset(token_key_split_offsets),
        };

        CudaStepMetadataRegions {
            span: CudaDeviceRegion {
                device_pointer: token_ids.device_pointer,
                byte_count: self
                    .fixed_cursor
                    .checked_byte_count_of_elements(&[span_byte_count], size_of::<u8>()),
            },
            token_ids,
            token_positions,
            token_page_table_offsets,
            readout_row_indices,
            sequence_token_starts,
            sequence_token_counts,
            sequence_slots,
            attention_query_tiles,
            delta_rule_chunks,
            convolution_token_chunks,
            sequence_mid_segment_snapshot_starts,
            sequence_mid_segment_snapshot_counts,
            mid_segment_snapshot_token_counts_in_segment,
            mid_segment_snapshot_fragment_addresses,
            token_key_split_offsets,
            region_byte_offsets,
        }
    }

    fn step_metadata_span_byte_count(
        &mut self,
        CudaDeviceRegion {
            device_pointer: first_device_pointer,
            ..
        }: CudaDeviceRegion,
        CudaDeviceRegion {
            device_pointer: last_device_pointer,
            byte_count: last_byte_count,
        }: CudaDeviceRegion,
    ) -> u32 {
        self.fixed_cursor.checked_value(
            u64::try_from(last_byte_count)
                .ok()
                .and_then(|byte_count| last_device_pointer.checked_add(byte_count))
                .and_then(|end_device_pointer| end_device_pointer.checked_sub(first_device_pointer))
                .and_then(|byte_count| u32::try_from(byte_count).ok()),
            CudaMemoryLayoutError::StepMetadataSpanByteCountExceedsU32,
        )
    }

    fn swiglu_mlp_regions(&mut self, swiglu: &SwigluMlpLayout) -> CudaSwigluMlpRegions {
        self.widest_intermediate_width = self
            .widest_intermediate_width
            .max(swiglu.gate.shape.output_width.get());

        let gate_and_up = if [&swiglu.gate, &swiglu.up]
            .into_iter()
            .all(Self::is_unadapted_unquantized)
        {
            let ConcatenatedRowsRegion { region, row_count } = self.concatenated_projection_rows(
                &[&swiglu.gate, &swiglu.up],
                swiglu.gate.shape.input_width.columns(),
            );

            CudaMlpGateAndUpWeights::Fused {
                weights: CudaMlpFusedGateAndUpWeights::Bf16 { weight: region },
                output_column_count: self.fixed_cursor.checked_nonzero(
                    NonZeroU32::new(row_count),
                    CudaMemoryLayoutError::WidthOverflow,
                ),
            }
        } else if let [
            ProjectionLayout {
                weights: ProjectionWeights::Nvfp4(gate_weights),
                shape: gate_shape,
            },
            ProjectionLayout {
                weights: ProjectionWeights::Nvfp4(up_weights),
                shape: up_shape,
            },
        ] = [&swiglu.gate, &swiglu.up]
        {
            let input_global_scale = self.nvfp4_input_global_scale(&[&swiglu.gate, &swiglu.up]);

            self.nvfp4_fused_gate_and_up(
                [gate_weights, up_weights],
                [*gate_shape, *up_shape],
                input_global_scale,
            )
        } else {
            CudaMlpGateAndUpWeights::Separate(Box::new(CudaMlpSeparateGateAndUpWeights {
                projection_input_quantization: self
                    .shared_input_quantization(&[&swiglu.gate, &swiglu.up]),
                gate: self.projection(&swiglu.gate, &[&swiglu.gate, &swiglu.up]),
                up: self.projection(&swiglu.up, &[&swiglu.gate, &swiglu.up]),
            }))
        };

        CudaSwigluMlpRegions {
            layout: swiglu.clone(),
            weights: CudaMlpWeightRegions {
                gate_and_up,
                down: self.projection(&swiglu.down, &[&swiglu.down]),
            },
        }
    }

    fn tensor_rows(
        &mut self,
        tensor_name: &str,
        row_width: NonZeroU32,
        row_ranges: Vec<RowRange>,
        device_format: DeviceWeightFormat,
    ) -> CudaDeviceRegion {
        let row_count = row_ranges.iter().try_fold(
            0_u32,
            |row_count,
             &RowRange {
                 row_count: range_row_count,
                 ..
             }| { row_count.checked_add(range_row_count) },
        );
        let row_count = self.fixed_cursor.checked_width(row_count);
        let region = self.fixed_cursor.region_of_elements(
            &[row_count, row_width.get()],
            device_format.element_byte_count(),
            FIXED_REGION_ALIGNMENT,
        );

        self.weight_uploads.push(WeightUpload {
            region,
            source: WeightUploadSource::TensorRows {
                tensor_name: tensor_name.to_owned(),
                row_width,
                row_ranges,
                device_format,
            },
        });

        region
    }

    fn u32_elements(&mut self, element_count: u32) -> CudaDeviceRegion {
        self.fixed_cursor.region_of_elements(
            &[element_count],
            size_of::<u32>(),
            FIXED_REGION_ALIGNMENT,
        )
    }
}
