use std::cell::RefCell;
use std::num::NonZeroU32;

use mist_batch_dimension_expressions::forward_pass_count_expression::ForwardPassCountExpression;
use mist_batch_dimension_expressions::forward_pass_counts::ForwardPassCounts;
use mist_cuda_activation_quantization_kernels::activation_quantization_launch::ActivationQuantizationLaunch;
use mist_cuda_activation_quantization_kernels::quantize_fp8_e4m3_token_rows::QuantizeFp8E4m3TokenRows;
use mist_cuda_activation_quantization_kernels::quantize_nvfp4_token_rows::QuantizeNvfp4TokenRows;
use mist_cuda_arena_layout::attention_widths::AttentionWidths;
use mist_cuda_arena_layout::cuda_attention_norm_and_output_weight_regions::CudaAttentionNormAndOutputWeightRegions;
use mist_cuda_arena_layout::cuda_attention_regions::CudaAttentionRegions;
use mist_cuda_arena_layout::cuda_bf16_projection_weights::CudaBf16ProjectionWeights;
use mist_cuda_arena_layout::cuda_decoder_stack_regions::CudaDecoderStackRegions;
use mist_cuda_arena_layout::cuda_delta_net_beta_and_decay_projections::CudaDeltaNetBetaAndDecayProjections;
use mist_cuda_arena_layout::cuda_delta_net_fp8_e4m3_input_projections::CudaDeltaNetFp8E4m3InputProjections;
use mist_cuda_arena_layout::cuda_delta_net_input_projections::CudaDeltaNetInputProjections;
use mist_cuda_arena_layout::cuda_delta_net_regions::CudaDeltaNetRegions;
use mist_cuda_arena_layout::cuda_delta_net_separate_input_projections::CudaDeltaNetSeparateInputProjections;
use mist_cuda_arena_layout::cuda_delta_net_weight_regions::CudaDeltaNetWeightRegions;
use mist_cuda_arena_layout::cuda_delta_net_workspace_regions::CudaDeltaNetWorkspaceRegions;
use mist_cuda_arena_layout::cuda_embedding_regions::CudaEmbeddingRegions;
use mist_cuda_arena_layout::cuda_fp8_e4m3_input_regions::CudaFp8E4m3InputRegions;
use mist_cuda_arena_layout::cuda_fp8_e4m3_projection_weights::CudaFp8E4m3ProjectionWeights;
use mist_cuda_arena_layout::cuda_fp8_e4m3_weight_rows::CudaFp8E4m3WeightRows;
use mist_cuda_arena_layout::cuda_full_attention_regions::CudaFullAttentionRegions;
use mist_cuda_arena_layout::cuda_gated_attention_input_projections::CudaGatedAttentionInputProjections;
use mist_cuda_arena_layout::cuda_hybrid_stack_regions::CudaHybridStackRegions;
use mist_cuda_arena_layout::cuda_hybrid_token_mixer_regions::CudaHybridTokenMixerRegions;
use mist_cuda_arena_layout::cuda_key_value_regions::CudaKeyValueRegions;
use mist_cuda_arena_layout::cuda_kv_cache_scale_regions::CudaKvCacheScaleRegions;
use mist_cuda_arena_layout::cuda_layer_regions::CudaLayerRegions;
use mist_cuda_arena_layout::cuda_low_rank_update::CudaLowRankUpdate;
use mist_cuda_arena_layout::cuda_memory_layout::CudaMemoryLayout;
use mist_cuda_arena_layout::cuda_mixture_of_experts_regions::CudaMixtureOfExpertsRegions;
use mist_cuda_arena_layout::cuda_mlp_fused_gate_and_up_weights::CudaMlpFusedGateAndUpWeights;
use mist_cuda_arena_layout::cuda_mlp_gate_and_up_weights::CudaMlpGateAndUpWeights;
use mist_cuda_arena_layout::cuda_mlp_intermediate_regions::CudaMlpIntermediateRegions;
use mist_cuda_arena_layout::cuda_mlp_regions::CudaMlpRegions;
use mist_cuda_arena_layout::cuda_mlp_separate_gate_and_up_weights::CudaMlpSeparateGateAndUpWeights;
use mist_cuda_arena_layout::cuda_mlp_weight_regions::CudaMlpWeightRegions;
use mist_cuda_arena_layout::cuda_nvfp4_expert_input_global_scale_regions::CudaNvfp4ExpertInputGlobalScaleRegions;
use mist_cuda_arena_layout::cuda_nvfp4_expert_weight_regions::CudaNvfp4ExpertWeightRegions;
use mist_cuda_arena_layout::cuda_nvfp4_input_regions::CudaNvfp4InputRegions;
use mist_cuda_arena_layout::cuda_nvfp4_projection_weights::CudaNvfp4ProjectionWeights;
use mist_cuda_arena_layout::cuda_nvfp4_weight_rows::CudaNvfp4WeightRows;
use mist_cuda_arena_layout::cuda_projection_adaptation::CudaProjectionAdaptation;
use mist_cuda_arena_layout::cuda_projection_weights::CudaProjectionWeights;
use mist_cuda_arena_layout::cuda_recurrent_state_fragment_indices::CudaRecurrentStateFragmentIndices;
use mist_cuda_arena_layout::cuda_rms_norm_regions::CudaRmsNormRegions;
use mist_cuda_arena_layout::cuda_separate_attention_input_projections::CudaSeparateAttentionInputProjections;
use mist_cuda_arena_layout::cuda_swiglu_mlp_regions::CudaSwigluMlpRegions;
use mist_cuda_arena_layout::delta_net_widths::DeltaNetWidths;
use mist_cuda_arena_layout::projection_input_quantization::ProjectionInputQuantization;
use mist_cuda_dense_projection_kernels::dense_projection_launch::DenseProjectionLaunch;
use mist_cuda_dense_projection_kernels::fp8_e4m3_linear_rows::Fp8E4m3LinearRows;
use mist_cuda_dense_projection_kernels::fp8_e4m3_split_output_linear_rows::Fp8E4m3SplitOutputLinearRows;
use mist_cuda_dense_projection_kernels::fp8_e4m3_weight::Fp8E4m3Weight;
use mist_cuda_dense_projection_kernels::linear_rows::LinearRows;
use mist_cuda_dense_projection_kernels::low_rank_updated_linear_rows::LowRankUpdatedLinearRows;
use mist_cuda_dense_projection_kernels::nvfp4_linear_rows::Nvfp4LinearRows;
use mist_cuda_dense_projection_kernels::nvfp4_weight::Nvfp4Weight;
use mist_cuda_dense_projection_kernels::paired_bf16_projection::PairedBf16Projection;
use mist_cuda_dense_projection_kernels::paired_fp8_e4m3_and_bf16_projections::PairedFp8E4m3AndBf16Projections;
use mist_cuda_dense_projection_kernels::projection_output_segment::ProjectionOutputSegment;
use mist_cuda_dense_projection_kernels::projection_output_segments::ProjectionOutputSegments;
use mist_cuda_dense_projection_kernels::split_output_linear_rows::SplitOutputLinearRows;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_embedding_lookup_kernels::embedding_lookup_launch::EmbeddingLookupLaunch;
use mist_cuda_embedding_lookup_kernels::gather_embedding_rows::GatherEmbeddingRows;
use mist_cuda_gated_delta_rule_kernels::causal_convolve_channels::CausalConvolveChannels;
use mist_cuda_gated_delta_rule_kernels::convolution_states::ConvolutionStates;
use mist_cuda_gated_delta_rule_kernels::convolve_channels_and_derive_token_gates::ConvolveChannelsAndDeriveTokenGates;
use mist_cuda_gated_delta_rule_kernels::delta_rule_chunk_coefficients::DeltaRuleChunkCoefficients;
use mist_cuda_gated_delta_rule_kernels::delta_rule_decay_parameters::DeltaRuleDecayParameters;
use mist_cuda_gated_delta_rule_kernels::delta_rule_head_normalization::DeltaRuleHeadNormalization;
use mist_cuda_gated_delta_rule_kernels::delta_rule_states::DeltaRuleStates;
use mist_cuda_gated_delta_rule_kernels::delta_rule_token_gate_inputs::DeltaRuleTokenGateInputs;
use mist_cuda_gated_delta_rule_kernels::delta_rule_token_inputs::DeltaRuleTokenInputs;
use mist_cuda_gated_delta_rule_kernels::derive_delta_rule_inputs::DeriveDeltaRuleInputs;
use mist_cuda_gated_delta_rule_kernels::derive_delta_rule_token_gates::DeriveDeltaRuleTokenGates;
use mist_cuda_gated_delta_rule_kernels::gated_delta_rule_heads::GatedDeltaRuleHeads;
use mist_cuda_gated_delta_rule_kernels::gated_delta_rule_launch::GatedDeltaRuleLaunch;
use mist_cuda_gated_delta_rule_kernels::mid_segment_snapshot_saves::MidSegmentSnapshotSaves;
use mist_cuda_gated_delta_rule_kernels::normalize_delta_rule_heads_and_derive_chunk_coefficients::NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients;
use mist_cuda_gated_delta_rule_kernels::recurrent_state_fragments::RecurrentStateFragments;
use mist_cuda_gated_delta_rule_kernels::segment_chunks::SegmentChunks;
use mist_cuda_gated_delta_rule_kernels::slotted_sequences::SlottedSequences;
use mist_cuda_kernel_buffer_argument_checks::token_row_columns::TokenRowColumns;
use mist_cuda_kernels::kernel_launch::KernelLaunch;
use mist_cuda_kernels::kernel_launch_list::KernelLaunchList;
use mist_cuda_kernels::kernel_launch_list_builder::KernelLaunchListBuilder;
use mist_cuda_normalization_kernels::add_rms_norm_and_quantize_rows::AddRmsNormAndQuantizeRows;
use mist_cuda_normalization_kernels::add_rms_norm_rows::AddRmsNormRows;
use mist_cuda_normalization_kernels::gated_rms_norm_rows::GatedRmsNormRows;
use mist_cuda_normalization_kernels::normalization_launch::NormalizationLaunch;
use mist_cuda_normalization_kernels::normalized_rows_quantization::NormalizedRowsQuantization;
use mist_cuda_normalization_kernels::rms_norm_rows::RmsNormRows;
use mist_cuda_paged_attention_kernels::attend_heads::AttendHeads;
use mist_cuda_paged_attention_kernels::attention_head_normalization::AttentionHeadNormalization;
use mist_cuda_paged_attention_kernels::attention_key_splits::AttentionKeySplits;
use mist_cuda_paged_attention_kernels::derive_rotary_cosines_and_sines::DeriveRotaryCosinesAndSines;
use mist_cuda_paged_attention_kernels::kv_cache_element::KvCacheElement;
use mist_cuda_paged_attention_kernels::kv_cells::KvCells;
use mist_cuda_paged_attention_kernels::normalize_and_rotate_attention_heads::NormalizeAndRotateAttentionHeads;
use mist_cuda_paged_attention_kernels::paged_attention_launch::PagedAttentionLaunch;
use mist_cuda_paged_attention_kernels::sigmoid_gate_elements::SigmoidGateElements;
use mist_cuda_paged_attention_kernels::static_kv_cache_scales::StaticKvCacheScales;
use mist_cuda_paged_attention_kernels::token_key_ranges::TokenKeyRanges;
use mist_cuda_paged_attention_kernels::write_kv_cells::WriteKvCells;
use mist_cuda_quantization_calibration_kernels::accumulate_running_absolute_maximum_of_rows::AccumulateRunningAbsoluteMaximumOfRows;
use mist_cuda_quantization_calibration_kernels::accumulate_upper_triangle_of_column_gram::AccumulateUpperTriangleOfColumnGram;
use mist_cuda_quantization_calibration_kernels::quantization_calibration_launch::QuantizationCalibrationLaunch;
use mist_cuda_quantization_calibration_kernels::scatter_rows::ScatterRows;
use mist_cuda_quantized_activation_row_formats::fp8_e4m3_activation_rows_and_row_scales::Fp8E4m3ActivationRowsAndRowScales;
use mist_cuda_quantized_activation_row_formats::nvfp4_activation_rows_and_block_scales::Nvfp4ActivationRowsAndBlockScales;
use mist_cuda_routed_experts_kernels::combine_expert_outputs::CombineExpertOutputs;
use mist_cuda_routed_experts_kernels::expert_routing::ExpertRouting;
use mist_cuda_routed_experts_kernels::expert_tiles::ExpertTiles;
use mist_cuda_routed_experts_kernels::group_expert_assignments::GroupExpertAssignments;
use mist_cuda_routed_experts_kernels::nvfp4_expert_input_rows::Nvfp4ExpertInputRows;
use mist_cuda_routed_experts_kernels::nvfp4_expert_linear_rows::Nvfp4ExpertLinearRows;
use mist_cuda_routed_experts_kernels::nvfp4_expert_weights::Nvfp4ExpertWeights;
use mist_cuda_routed_experts_kernels::route_tokens::RouteTokens;
use mist_cuda_routed_experts_kernels::routed_experts_launch::RoutedExpertsLaunch;
use mist_cuda_routed_experts_kernels::swiglu_and_quantize_nvfp4_grouped_rows::SwigluAndQuantizeNvfp4GroupedRows;
use mist_cuda_swiglu_kernels::swiglu_and_quantize_nvfp4_rows::SwigluAndQuantizeNvfp4Rows;
use mist_cuda_swiglu_kernels::swiglu_launch::SwigluLaunch;
use mist_cuda_swiglu_kernels::swiglu_rows::SwigluRows;
use mist_dense_float_dtype::dense_float_dtype::DenseFloatDtype;
use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;
use mist_transformer_decoder_tensor_inventory::attention_heads_layout::AttentionHeadsLayout;
use mist_transformer_decoder_tensor_inventory::attention_layout::AttentionLayout;
use mist_transformer_decoder_tensor_inventory::delta_rule_heads_layout::DeltaRuleHeadsLayout;
use mist_transformer_decoder_tensor_inventory::embedding_layout::EmbeddingLayout;
use mist_transformer_decoder_tensor_inventory::expert_projection_widths::ExpertProjectionWidths;
use mist_transformer_decoder_tensor_inventory::full_attention_layout::FullAttentionLayout;
use mist_transformer_decoder_tensor_inventory::gated_delta_net_layout::GatedDeltaNetLayout;
use mist_transformer_decoder_tensor_inventory::projection_layout::ProjectionLayout;
use mist_transformer_decoder_tensor_inventory::projection_shape::ProjectionShape;
use mist_transformer_decoder_tensor_inventory::shared_delta_net_layout::SharedDeltaNetLayout;
use mist_transformer_decoder_tensor_inventory::swiglu_mlp_layout::SwigluMlpLayout;

use crate::attention_shape::AttentionShape;
use crate::cuda_calibration_statistic_regions::CudaCalibrationStatisticRegions;
use crate::cuda_forward_pass_builder_error::CudaForwardPassBuilderError;
use crate::cuda_forward_pass_purpose::CudaForwardPassPurpose;
use crate::cuda_projection_input_statistic_regions::CudaProjectionInputStatisticRegions;
use crate::projection_input::ProjectionInput;
use crate::projection_output::ProjectionOutput;
use crate::residual_addition_rows::ResidualAdditionRows;
use crate::residual_stream_state::ResidualStreamState;
use crate::token_mixer_steps::TokenMixerSteps;

/// One launch row per token of the round.
const ROUND_TOKENS: ForwardPassCountExpression =
    ForwardPassCountExpression::TokensMultipliedBy(NonZeroU32::MIN);

#[derive(Debug)]
pub struct CudaForwardPassBuilder<'layout> {
    memory: &'layout CudaMemoryLayout,
    sequence_slot_count: NonZeroU32,
    kv_page_table_entry_count: NonZeroU32,
    attention_key_split_record_capacity: NonZeroU32,
    mid_segment_snapshot_capacity: NonZeroU32,
    launch_list_builder: RefCell<KernelLaunchListBuilder<ForwardPassCountExpression>>,
    forward_pass_purpose: &'layout CudaForwardPassPurpose,
}

impl<'layout> CudaForwardPassBuilder<'layout> {
    #[must_use]
    pub fn new(
        memory: &'layout CudaMemoryLayout,
        step_capacity: ForwardPassCounts,
        kv_page_table_entry_count: NonZeroU32,
        mid_segment_snapshot_capacity: NonZeroU32,
        forward_pass_purpose: &'layout CudaForwardPassPurpose,
    ) -> Self {
        Self {
            memory,
            sequence_slot_count: step_capacity.sequences,
            kv_page_table_entry_count,
            attention_key_split_record_capacity: step_capacity
                .attention_key_split_thread_blocks_per_token,
            mid_segment_snapshot_capacity,
            launch_list_builder: RefCell::new(KernelLaunchListBuilder::new(step_capacity)),
            forward_pass_purpose,
        }
    }

    /// # Errors
    ///
    /// Returns the [`CudaForwardPassBuilderError`] of a kernel launch whose arguments are invalid at the capacity, of calibration statistics at a mixture-of-experts layer or at an NVFP4 down projection's input, of decay input rows not carved after the beta input rows, or of a decoder with delta-net layers that lays out no recurrent state fragment.
    pub fn into_launch_list(
        self,
    ) -> Result<KernelLaunchList<ForwardPassCountExpression>, CudaForwardPassBuilderError> {
        let CudaMemoryLayout {
            embedding:
                CudaEmbeddingRegions {
                    layout:
                        EmbeddingLayout {
                            row_count,
                            width,
                            dtype,
                            ..
                        },
                    rows,
                },
            attention,
            layers,
            final_norm,
            workspace,
            ..
        } = self.memory;

        let gather_embedding_rows = GatherEmbeddingRows {
            embedding_rows: *rows,
            embedding_row_count: ForwardPassCountExpression::Fixed(*row_count),
            column_count: *width,
            token_ids: workspace.metadata.token_ids,
            token_count: ROUND_TOKENS,
            gathered_rows: workspace.hidden,
        };

        match dtype {
            DenseFloatDtype::Bf16 => self.push_launch(KernelLaunch::EmbeddingLookup(
                EmbeddingLookupLaunch::GatherEmbeddingRows(gather_embedding_rows),
            )),
            DenseFloatDtype::F32 => self.push_launch(KernelLaunch::EmbeddingLookup(
                EmbeddingLookupLaunch::GatherF32EmbeddingRows(gather_embedding_rows),
            )),
        }
        .and_then(|()| self.derive_rotary_cosines_and_sines(attention))
        .and_then(|()| {
            self.push_decoder_stack(layers, final_norm, *width, Self::attention_shape(attention))
        })
        .and_then(|()| match self.forward_pass_purpose {
            CudaForwardPassPurpose::ActivationStoreAdvanceToNextLayer { .. } => {
                self.push_launch(KernelLaunch::QuantizationCalibration(
                    QuantizationCalibrationLaunch::Scatter(ScatterRows {
                        rows: workspace.hidden,
                        row_count: ROUND_TOKENS,
                        column_count: *width,
                        destination_row_indices: workspace.metadata.token_ids,
                        destination_rows: *rows,
                        destination_row_count: *row_count,
                    }),
                ))
            }
            CudaForwardPassPurpose::Serving
            | CudaForwardPassPurpose::CalibrationStatistics { .. } => Ok(()),
        })
        .map(|()| self.launch_list_builder.into_inner().finish())
    }

    fn add_rms_norm<'region>(
        &self,
        CudaRmsNormRegions { layout, scale }: &CudaRmsNormRegions,
        ResidualAdditionRows {
            residual: residual_rows,
            branch: branch_rows,
            sum: sum_rows,
        }: ResidualAdditionRows,
        hidden_width: NonZeroU32,
        normalized_rows: &'region CudaDeviceRegion,
        input_quantization: ProjectionInputQuantization,
    ) -> Result<ProjectionInput<'region>, CudaForwardPassBuilderError> {
        let norm = AddRmsNormRows {
            residual_rows,
            branch_rows,
            sum_rows,
            scale: *scale,
            epsilon: layout.epsilon,
            token_count: ROUND_TOKENS,
            column_count: hidden_width,
            normalized_rows: *normalized_rows,
        };

        match input_quantization {
            ProjectionInputQuantization::Bf16 => self
                .push_launch(KernelLaunch::Normalization(
                    NormalizationLaunch::AddRmsNorm(norm),
                ))
                .map(|()| ProjectionInput::Bf16(normalized_rows)),
            ProjectionInputQuantization::Fp8E4m3 => {
                let fp8_e4m3_token_rows = self.fp8_e4m3_token_rows();

                self.push_launch(KernelLaunch::Normalization(
                    NormalizationLaunch::AddRmsNormAndQuantize(AddRmsNormAndQuantizeRows {
                        norm,
                        quantization: NormalizedRowsQuantization::Fp8E4m3(fp8_e4m3_token_rows),
                    }),
                ))
                .map(|()| ProjectionInput::Fp8E4m3 {
                    bf16_rows: normalized_rows,
                    fp8_e4m3_token_rows,
                })
            }
            ProjectionInputQuantization::Nvfp4 {
                input_global_scale,
                input_row_bytes,
            } => {
                let nvfp4_quantized_rows = self.nvfp4_quantized_rows();

                self.push_launch(KernelLaunch::Normalization(
                    NormalizationLaunch::AddRmsNormAndQuantize(AddRmsNormAndQuantizeRows {
                        norm,
                        quantization: NormalizedRowsQuantization::Nvfp4 {
                            input_global_scale,
                            quantized_rows: nvfp4_quantized_rows,
                            row_bytes: input_row_bytes,
                        },
                    }),
                ))
                .map(|()| ProjectionInput::Nvfp4 {
                    bf16_rows: normalized_rows,
                    nvfp4_quantized_rows,
                })
            }
        }
    }

    fn attend(
        &self,
        layout: &FullAttentionLayout,
        weights: &CudaAttentionNormAndOutputWeightRegions,
        cache: &CudaKeyValueRegions,
        shape: AttentionShape,
    ) -> Result<(), CudaForwardPassBuilderError> {
        self.normalize_and_rotate_heads(layout, weights, ROUND_TOKENS, shape)
            .and_then(|()| self.record_key_and_value_absolute_maxima(shape.key_value_width))
            .and_then(|()| self.write_and_attend(cache))
    }

    const fn attention_shape(
        CudaAttentionRegions {
            layout:
                AttentionLayout {
                    heads:
                        AttentionHeadsLayout {
                            query_head_count,
                            key_value_head_count,
                            ..
                        },
                    ..
                },
            widths:
                AttentionWidths {
                    query_width,
                    key_value_width,
                    rotated_pair_count,
                },
            ..
        }: &CudaAttentionRegions,
    ) -> AttentionShape {
        AttentionShape {
            query_width: *query_width,
            key_value_width: *key_value_width,
            query_rows: ForwardPassCountExpression::TokensMultipliedBy(*query_head_count),
            key_value_rows: ForwardPassCountExpression::TokensMultipliedBy(*key_value_head_count),
            query_elements: ForwardPassCountExpression::TokensMultipliedBy(*query_width),
            rotated_pair_count: *rotated_pair_count,
        }
    }

    fn combine_expert_outputs(
        &self,
        ExpertRouting {
            experts_per_token, ..
        }: ExpertRouting,
        hidden_width: NonZeroU32,
        output_rows: &CudaDeviceRegion,
    ) -> Result<(), CudaForwardPassBuilderError> {
        let workspace = &self.memory.workspace.mixture_of_experts;

        self.push_launch(KernelLaunch::RoutedExperts(
            RoutedExpertsLaunch::CombineExpertOutputs(CombineExpertOutputs {
                token_expert_routing_weights: workspace.token_expert_routing_weights,
                assignment_grouped_row_indices: workspace.assignment_grouped_row_indices,
                expert_output_rows: workspace.expert_outputs,
                experts_per_token,
                column_count: hidden_width,
                token_count: ROUND_TOKENS,
                output_rows: *output_rows,
            }),
        ))
    }

    fn convolution_and_token_gates_arguments(
        &self,
        CudaDeltaNetRegions {
            layout:
                SharedDeltaNetLayout {
                    convolution_kernel_size,
                    heads:
                        DeltaRuleHeadsLayout {
                            value_head_count, ..
                        },
                    ..
                },
            widths:
                DeltaNetWidths {
                    queries_keys_values,
                    ..
                },
            workspace: delta_net,
            ..
        }: &CudaDeltaNetRegions,
        CudaDeltaNetWeightRegions {
            convolution_weights,
            decay_rates,
            dt_biases,
            ..
        }: &CudaDeltaNetWeightRegions,
        gate_inputs: DeltaRuleTokenGateInputs,
        CudaRecurrentStateFragmentIndices { convolution, .. }: CudaRecurrentStateFragmentIndices,
    ) -> Result<
        ConvolveChannelsAndDeriveTokenGates<ForwardPassCountExpression>,
        CudaForwardPassBuilderError,
    > {
        self.recurrent_state_fragments(convolution)
            .map(|fragments| ConvolveChannelsAndDeriveTokenGates {
                convolution: CausalConvolveChannels {
                    inputs: delta_net.queries_keys_values,
                    channel_kernels: *convolution_weights,
                    token_count: ROUND_TOKENS,
                    sequences: self.slotted_sequences(),
                    token_chunks: SegmentChunks {
                        chunks: self.memory.workspace.metadata.convolution_token_chunks,
                        chunk_count: ForwardPassCountExpression::ConvolutionTokenChunks,
                    },
                    states: ConvolutionStates {
                        fragments,
                        channel_count: *queries_keys_values,
                        kernel_size: *convolution_kernel_size,
                    },
                    mid_segment_snapshot_saves: self.mid_segment_snapshot_saves(),
                    outputs: delta_net.convolved_queries_keys_values,
                },
                token_gates: DeriveDeltaRuleTokenGates {
                    gate_inputs,
                    decay_parameters: DeltaRuleDecayParameters {
                        decay_rates: *decay_rates,
                        dt_biases: *dt_biases,
                    },
                    token_count: ROUND_TOKENS,
                    value_head_count: *value_head_count,
                    token_gates: delta_net.token_gates,
                },
            })
    }

    fn delta_rule_token_gate_inputs(
        GatedDeltaNetLayout {
            beta_projection,
            decay_projection,
            ..
        }: &GatedDeltaNetLayout,
        CudaDeltaNetWorkspaceRegions {
            token_gate_inputs, ..
        }: &CudaDeltaNetWorkspaceRegions,
        CudaDeltaNetWeightRegions {
            input_projections, ..
        }: &CudaDeltaNetWeightRegions,
    ) -> Result<DeltaRuleTokenGateInputs, CudaForwardPassBuilderError> {
        let beta_width = beta_projection.shape.output_width;
        let beta_input_rows_byte_count = token_gate_inputs.byte_count / 2;
        let gate_inputs_in_separate_rows = || {
            token_gate_inputs
                .sub_region(beta_input_rows_byte_count, beta_input_rows_byte_count)
                .map_err(CudaForwardPassBuilderError::DecayInputRowsNotCarvedAfterBetaInputRows)
                .map(|decay_rows| DeltaRuleTokenGateInputs {
                    decay_inputs: TokenRowColumns {
                        rows: decay_rows,
                        row_column_count: decay_projection.shape.output_width,
                        first_column: 0,
                    },
                    beta_inputs: TokenRowColumns {
                        rows: CudaDeviceRegion {
                            device_pointer: token_gate_inputs.device_pointer,
                            byte_count: beta_input_rows_byte_count,
                        },
                        row_column_count: beta_width,
                        first_column: 0,
                    },
                })
        };

        let gate_inputs_of_beta_and_decay =
            |beta_and_decay: &CudaDeltaNetBetaAndDecayProjections| match beta_and_decay {
                CudaDeltaNetBetaAndDecayProjections::BetaThenDecayRows {
                    output_column_count,
                    ..
                } => Ok(DeltaRuleTokenGateInputs {
                    decay_inputs: TokenRowColumns {
                        rows: *token_gate_inputs,
                        row_column_count: *output_column_count,
                        first_column: beta_width.get(),
                    },
                    beta_inputs: TokenRowColumns {
                        rows: *token_gate_inputs,
                        row_column_count: *output_column_count,
                        first_column: 0,
                    },
                }),
                CudaDeltaNetBetaAndDecayProjections::Separate { .. } => {
                    gate_inputs_in_separate_rows()
                }
            };

        match input_projections {
            CudaDeltaNetInputProjections::Bf16Fused { .. } => gate_inputs_in_separate_rows(),
            CudaDeltaNetInputProjections::Fp8E4m3QueryKeyValueAndOutputGateFused(
                fp8_e4m3_input_projections,
            ) => gate_inputs_of_beta_and_decay(&fp8_e4m3_input_projections.beta_and_decay),
            CudaDeltaNetInputProjections::Separate(separate_input_projections) => {
                gate_inputs_of_beta_and_decay(&separate_input_projections.beta_and_decay)
            }
        }
    }

    fn derive_rotary_cosines_and_sines(
        &self,
        CudaAttentionRegions {
            widths: AttentionWidths {
                rotated_pair_count, ..
            },
            rotary_inverse_frequencies,
            ..
        }: &CudaAttentionRegions,
    ) -> Result<(), CudaForwardPassBuilderError> {
        let workspace = &self.memory.workspace;

        self.push_launch(KernelLaunch::PagedAttention(
            PagedAttentionLaunch::DeriveRotaryCosinesAndSines(DeriveRotaryCosinesAndSines {
                positions: workspace.metadata.token_positions,
                inverse_frequencies: *rotary_inverse_frequencies,
                token_count: ROUND_TOKENS,
                rotated_pair_count: *rotated_pair_count,
                rotary_cosines: workspace.attention.rotary_cosines,
                rotary_sines: workspace.attention.rotary_sines,
            }),
        ))
    }

    fn ensure_fp8_e4m3_token_rows(
        &self,
        input: ProjectionInput<'_>,
        row_count: ForwardPassCountExpression,
        input_column_count: NonZeroU32,
    ) -> Result<Fp8E4m3ActivationRowsAndRowScales, CudaForwardPassBuilderError> {
        match input {
            ProjectionInput::Bf16(rows)
            | ProjectionInput::Nvfp4 {
                bf16_rows: rows, ..
            } => self.fp8_e4m3_token_rows_quantized_from(rows, row_count, input_column_count),
            ProjectionInput::Fp8E4m3 {
                fp8_e4m3_token_rows,
                ..
            } => Ok(fp8_e4m3_token_rows),
        }
    }

    fn ensure_nvfp4_quantized_rows(
        &self,
        input: ProjectionInput<'_>,
        row_count: ForwardPassCountExpression,
        row_bytes: Nvfp4RowBytes,
        input_global_scale: CudaDeviceRegion,
    ) -> Result<Nvfp4ActivationRowsAndBlockScales, CudaForwardPassBuilderError> {
        match input {
            ProjectionInput::Nvfp4 {
                nvfp4_quantized_rows,
                ..
            } => Ok(nvfp4_quantized_rows),
            ProjectionInput::Bf16(rows)
            | ProjectionInput::Fp8E4m3 {
                bf16_rows: rows, ..
            } => {
                self.nvfp4_token_rows_quantized_from(rows, row_count, row_bytes, input_global_scale)
            }
        }
    }

    const fn expert_tiles(&self) -> ExpertTiles {
        let workspace = &self.memory.workspace.mixture_of_experts;

        ExpertTiles {
            experts: workspace.tile_experts,
            first_rows: workspace.tile_first_rows,
            row_counts: workspace.tile_row_counts,
            count: workspace.tile_count,
        }
    }

    const fn fp8_e4m3_token_rows(&self) -> Fp8E4m3ActivationRowsAndRowScales {
        let CudaFp8E4m3InputRegions {
            code_rows,
            token_scales,
        } = self.memory.workspace.fp8_e4m3_inputs;

        Fp8E4m3ActivationRowsAndRowScales {
            code_rows,
            row_scales: token_scales,
        }
    }

    fn fp8_e4m3_token_rows_quantized_from(
        &self,
        input_rows: &CudaDeviceRegion,
        row_count: ForwardPassCountExpression,
        column_count: NonZeroU32,
    ) -> Result<Fp8E4m3ActivationRowsAndRowScales, CudaForwardPassBuilderError> {
        let quantized_rows = self.fp8_e4m3_token_rows();

        self.push_launch(KernelLaunch::ActivationQuantization(
            ActivationQuantizationLaunch::QuantizeFp8E4m3TokenRows(QuantizeFp8E4m3TokenRows {
                input_rows: *input_rows,
                token_count: row_count,
                column_count,
                quantized_rows,
            }),
        ))
        .map(|()| quantized_rows)
    }

    fn hybrid_token_mixer_input_quantization(
        token_mixer: &CudaHybridTokenMixerRegions,
    ) -> ProjectionInputQuantization {
        match token_mixer {
            CudaHybridTokenMixerRegions::GatedDeltaNet { weights, .. } => {
                match &weights.input_projections {
                    CudaDeltaNetInputProjections::Bf16Fused { .. } => {
                        ProjectionInputQuantization::Bf16
                    }
                    CudaDeltaNetInputProjections::Fp8E4m3QueryKeyValueAndOutputGateFused(_) => {
                        ProjectionInputQuantization::Fp8E4m3
                    }
                    CudaDeltaNetInputProjections::Separate(separate_input_projections) => {
                        separate_input_projections.projection_input_quantization
                    }
                }
            }
            CudaHybridTokenMixerRegions::GatedFullAttention {
                input_projections, ..
            } => match input_projections {
                CudaGatedAttentionInputProjections::Bf16Fused { .. } => {
                    ProjectionInputQuantization::Bf16
                }
                CudaGatedAttentionInputProjections::Fp8E4m3Fused { .. } => {
                    ProjectionInputQuantization::Fp8E4m3
                }
                CudaGatedAttentionInputProjections::Separate(separate_input_projections) => {
                    separate_input_projections.projection_input_quantization
                }
            },
        }
    }

    const fn mid_segment_snapshot_saves(&self) -> MidSegmentSnapshotSaves {
        let metadata = &self.memory.workspace.metadata;

        MidSegmentSnapshotSaves {
            sequence_snapshot_starts: metadata.sequence_mid_segment_snapshot_starts,
            sequence_snapshot_counts: metadata.sequence_mid_segment_snapshot_counts,
            snapshot_token_counts_in_segment: metadata.mid_segment_snapshot_token_counts_in_segment,
            fragment_addresses: metadata.mid_segment_snapshot_fragment_addresses,
            snapshot_capacity: self.mid_segment_snapshot_capacity,
        }
    }

    fn mix_full_attention(
        &self,
        CudaFullAttentionRegions {
            layout,
            input_projections,
            weights,
            cache,
        }: &CudaFullAttentionRegions,
        input: ProjectionInput<'_>,
        hidden_width: NonZeroU32,
        attention_shape: AttentionShape,
    ) -> Result<(), CudaForwardPassBuilderError> {
        let workspace = &self.memory.workspace;
        let attention = &workspace.attention;

        self.project(
            input,
            &input_projections.query,
            ROUND_TOKENS,
            hidden_width,
            [ProjectionOutput {
                output_width: attention_shape.query_width,
                output_rows: &attention.queries,
            }],
        )
        .and_then(|()| {
            self.project_attention_keys_and_values(
                input,
                input_projections,
                hidden_width,
                attention_shape,
            )
        })
        .and_then(|()| self.attend(layout, weights, cache, attention_shape))
        .and_then(|()| {
            self.record_input_statistics(
                |&CudaCalibrationStatisticRegions {
                     token_mixer_output_projection_input,
                     ..
                 }| token_mixer_output_projection_input,
                &attention.attended,
                layout.output_projection.shape.input_width.columns(),
            )
        })
        .and_then(|()| {
            self.project_layout(
                &attention.attended,
                &weights.output,
                &layout.output_projection,
                ROUND_TOKENS,
                &workspace.mixed,
            )
        })
    }

    fn mix_hybrid_token_mixer(
        &self,
        token_mixer: &CudaHybridTokenMixerRegions,
        input: ProjectionInput<'_>,
        hidden_width: NonZeroU32,
        attention_shape: AttentionShape,
        delta_net: &CudaDeltaNetRegions,
    ) -> Result<(), CudaForwardPassBuilderError> {
        let workspace = &self.memory.workspace;
        let attention = &workspace.attention;

        match token_mixer {
            CudaHybridTokenMixerRegions::GatedDeltaNet {
                layout,
                weights,
                state_fragments,
            } => Self::delta_rule_token_gate_inputs(layout, &delta_net.workspace, weights)
                .and_then(|gate_inputs| {
                    self.project_delta_net_inputs(
                        layout,
                        delta_net,
                        weights,
                        gate_inputs,
                        input,
                        hidden_width,
                    )
                    .and_then(|()| {
                        self.convolution_and_token_gates_arguments(
                            delta_net,
                            weights,
                            gate_inputs,
                            *state_fragments,
                        )
                    })
                    .and_then(|convolution_and_token_gates| {
                        self.push_delta_rule(
                            delta_net,
                            &convolution_and_token_gates,
                            *state_fragments,
                        )
                    })
                    .and_then(|()| {
                        self.project_delta_net_outputs(layout, delta_net, weights, ROUND_TOKENS)
                    })
                }),
            CudaHybridTokenMixerRegions::GatedFullAttention {
                layout,
                input_projections,
                weights,
                cache,
            } => self
                .project_gated_attention_inputs(
                    input,
                    input_projections,
                    hidden_width,
                    attention_shape,
                )
                .and_then(|()| self.attend(layout, weights, cache, attention_shape))
                .and_then(|()| {
                    self.push_launch(KernelLaunch::PagedAttention(
                        PagedAttentionLaunch::SigmoidGateElements(SigmoidGateElements {
                            values: attention.attended,
                            gates: attention.gates,
                            element_count: attention_shape.query_elements,
                            output: attention.gated,
                        }),
                    ))
                })
                .and_then(|()| {
                    self.record_input_statistics(
                        |&CudaCalibrationStatisticRegions {
                             token_mixer_output_projection_input,
                             ..
                         }| token_mixer_output_projection_input,
                        &attention.gated,
                        layout.output_projection.shape.input_width.columns(),
                    )
                })
                .and_then(|()| {
                    self.project_layout(
                        &attention.gated,
                        &weights.output,
                        &layout.output_projection,
                        ROUND_TOKENS,
                        &workspace.mixed,
                    )
                }),
        }
    }

    fn mlp_input_quantization(mlp: &CudaMlpRegions) -> ProjectionInputQuantization {
        match mlp {
            CudaMlpRegions::MixtureOfExperts(mixture_of_experts) => {
                let CudaMixtureOfExpertsRegions {
                    expert_gate_and_up_projections,
                    expert_input_global_scales:
                        CudaNvfp4ExpertInputGlobalScaleRegions { gate_and_up, .. },
                    ..
                } = &**mixture_of_experts;

                ProjectionInputQuantization::Nvfp4 {
                    input_global_scale: *gate_and_up,
                    input_row_bytes: expert_gate_and_up_projections.input_row_bytes,
                }
            }
            CudaMlpRegions::Swiglu(swiglu) => match &swiglu.weights.gate_and_up {
                CudaMlpGateAndUpWeights::Fused {
                    weights: CudaMlpFusedGateAndUpWeights::Bf16 { .. },
                    ..
                } => ProjectionInputQuantization::Bf16,
                CudaMlpGateAndUpWeights::Fused {
                    weights:
                        CudaMlpFusedGateAndUpWeights::Nvfp4 {
                            input_global_scale,
                            input_row_bytes,
                            ..
                        },
                    ..
                } => ProjectionInputQuantization::Nvfp4 {
                    input_global_scale: *input_global_scale,
                    input_row_bytes: *input_row_bytes,
                },
                CudaMlpGateAndUpWeights::Separate(separate) => {
                    separate.projection_input_quantization
                }
            },
        }
    }

    fn normalize_and_rotate_heads(
        &self,
        FullAttentionLayout {
            query_norm,
            key_norm,
            ..
        }: &FullAttentionLayout,
        CudaAttentionNormAndOutputWeightRegions {
            query_norm_scale,
            key_norm_scale,
            ..
        }: &CudaAttentionNormAndOutputWeightRegions,
        token_count: ForwardPassCountExpression,
        AttentionShape {
            rotated_pair_count, ..
        }: AttentionShape,
    ) -> Result<(), CudaForwardPassBuilderError> {
        let attention = &self.memory.workspace.attention;
        let CudaAttentionRegions {
            layout:
                AttentionLayout {
                    heads:
                        AttentionHeadsLayout {
                            query_head_count,
                            key_value_head_count,
                            head_dimension,
                        },
                    ..
                },
            ..
        } = &self.memory.attention;

        self.push_launch(KernelLaunch::PagedAttention(
            PagedAttentionLaunch::NormalizeAndRotateAttentionHeads(
                NormalizeAndRotateAttentionHeads {
                    query_heads: AttentionHeadNormalization {
                        input_rows: attention.queries,
                        scale: *query_norm_scale,
                        epsilon: query_norm.epsilon,
                        head_count: *query_head_count,
                        output_rows: attention.normalized_queries,
                    },
                    key_heads: AttentionHeadNormalization {
                        input_rows: attention.keys,
                        scale: *key_norm_scale,
                        epsilon: key_norm.epsilon,
                        head_count: *key_value_head_count,
                        output_rows: attention.normalized_keys,
                    },
                    rotary_cosines: attention.rotary_cosines,
                    rotary_sines: attention.rotary_sines,
                    token_count,
                    head_column_count: *head_dimension,
                    rotated_pair_count,
                },
            ),
        ))
    }

    fn normalize_residual_stream<'region>(
        &self,
        residual_stream_state: ResidualStreamState,
        norm: &CudaRmsNormRegions,
        hidden_width: NonZeroU32,
        normalized_rows: &'region CudaDeviceRegion,
        input_quantization: ProjectionInputQuantization,
    ) -> Result<ProjectionInput<'region>, CudaForwardPassBuilderError> {
        let workspace = &self.memory.workspace;

        match residual_stream_state {
            ResidualStreamState::NothingPending => self
                .rms_norm(
                    norm,
                    &workspace.hidden,
                    ROUND_TOKENS,
                    hidden_width,
                    normalized_rows,
                )
                .and_then(|()| {
                    self.projection_input_quantized_as(
                        normalized_rows,
                        ROUND_TOKENS,
                        hidden_width,
                        input_quantization,
                    )
                }),
            ResidualStreamState::MlpOutputPending => self.add_rms_norm(
                norm,
                ResidualAdditionRows {
                    residual: workspace.residual,
                    branch: workspace.mixed,
                    sum: workspace.hidden,
                },
                hidden_width,
                normalized_rows,
                input_quantization,
            ),
        }
    }

    const fn nvfp4_quantized_rows(&self) -> Nvfp4ActivationRowsAndBlockScales {
        let CudaNvfp4InputRegions {
            packed_code_rows,
            block_scale_rows,
        } = self.memory.workspace.nvfp4_inputs;

        Nvfp4ActivationRowsAndBlockScales {
            packed_code_rows,
            block_scale_rows,
        }
    }

    fn nvfp4_token_rows_quantized_from(
        &self,
        input_rows: &CudaDeviceRegion,
        row_count: ForwardPassCountExpression,
        row_bytes: Nvfp4RowBytes,
        input_global_scale: CudaDeviceRegion,
    ) -> Result<Nvfp4ActivationRowsAndBlockScales, CudaForwardPassBuilderError> {
        let quantized_rows = self.nvfp4_quantized_rows();

        self.push_launch(KernelLaunch::ActivationQuantization(
            ActivationQuantizationLaunch::QuantizeNvfp4TokenRows(QuantizeNvfp4TokenRows {
                input_rows: *input_rows,
                token_count: row_count,
                row_bytes,
                input_global_scale,
                quantized_rows,
            }),
        ))
        .map(|()| quantized_rows)
    }

    fn project<const PIECE_COUNT: usize>(
        &self,
        input: ProjectionInput<'_>,
        weights: &CudaProjectionWeights<PIECE_COUNT>,
        row_count: ForwardPassCountExpression,
        input_column_count: NonZeroU32,
        outputs: [ProjectionOutput<'_>; PIECE_COUNT],
    ) -> Result<(), CudaForwardPassBuilderError> {
        match weights {
            CudaProjectionWeights::Bf16(CudaBf16ProjectionWeights { pieces, adaptation }) => self
                .project_bf16(
                    input.bf16_rows(),
                    pieces,
                    adaptation,
                    row_count,
                    input_column_count,
                    outputs,
                ),
            CudaProjectionWeights::Fp8E4m3(CudaFp8E4m3ProjectionWeights { pieces }) => self
                .ensure_fp8_e4m3_token_rows(input, row_count, input_column_count)
                .and_then(|fp8_e4m3_token_rows| {
                    pieces.iter().zip(outputs).try_for_each(
                        |(
                            &CudaFp8E4m3WeightRows {
                                code_rows,
                                output_channel_scales,
                            },
                            ProjectionOutput {
                                output_width,
                                output_rows,
                            },
                        )| {
                            self.push_launch(KernelLaunch::DenseProjection(Box::new(
                                DenseProjectionLaunch::Fp8E4m3LinearRows(Fp8E4m3LinearRows {
                                    input_rows: fp8_e4m3_token_rows,
                                    weight: Fp8E4m3Weight {
                                        code_rows,
                                        output_channel_scales,
                                    },
                                    row_count,
                                    input_column_count,
                                    output_column_count: output_width,
                                    output_rows: *output_rows,
                                }),
                            )))
                        },
                    )
                }),
            CudaProjectionWeights::Nvfp4(nvfp4_weights) => self
                .ensure_nvfp4_quantized_rows(
                    input,
                    row_count,
                    nvfp4_weights.input_row_bytes,
                    nvfp4_weights.input_global_scale,
                )
                .and_then(|nvfp4_quantized_rows| {
                    self.project_nvfp4_quantized_rows(
                        nvfp4_quantized_rows,
                        nvfp4_weights,
                        row_count,
                        outputs,
                    )
                }),
        }
    }

    fn project_attention_keys_and_values<TQueryWeights>(
        &self,
        input: ProjectionInput<'_>,
        CudaSeparateAttentionInputProjections { key, value, .. }: &CudaSeparateAttentionInputProjections<
            TQueryWeights,
        >,
        hidden_width: NonZeroU32,
        AttentionShape {
            key_value_width, ..
        }: AttentionShape,
    ) -> Result<(), CudaForwardPassBuilderError> {
        let workspace = &self.memory.workspace;
        let attention = &workspace.attention;

        self.project(
            input,
            key,
            ROUND_TOKENS,
            hidden_width,
            [ProjectionOutput {
                output_width: key_value_width,
                output_rows: &attention.keys,
            }],
        )
        .and_then(|()| {
            self.project(
                input,
                value,
                ROUND_TOKENS,
                hidden_width,
                [ProjectionOutput {
                    output_width: key_value_width,
                    output_rows: &attention.values,
                }],
            )
        })
    }

    fn project_bf16<const PIECE_COUNT: usize>(
        &self,
        input_rows: &CudaDeviceRegion,
        pieces: &[CudaDeviceRegion; PIECE_COUNT],
        adaptation: &CudaProjectionAdaptation<PIECE_COUNT>,
        row_count: ForwardPassCountExpression,
        input_column_count: NonZeroU32,
        outputs: [ProjectionOutput<'_>; PIECE_COUNT],
    ) -> Result<(), CudaForwardPassBuilderError> {
        match adaptation {
            CudaProjectionAdaptation::LowRank(low_rank_update) => {
                let CudaLowRankUpdate {
                    down,
                    up_pieces,
                    rank,
                    scale,
                } = low_rank_update.as_ref();
                let low_rank_rows = &self.memory.workspace.low_rank_rows;

                self.push_launch(KernelLaunch::DenseProjection(Box::new(
                    DenseProjectionLaunch::F32WeightLogitRows(LinearRows {
                        input_rows: *input_rows,
                        weight: *down,
                        row_count,
                        input_column_count,
                        output_column_count: *rank,
                        output_rows: *low_rank_rows,
                    }),
                )))
                .and_then(|()| {
                    pieces.iter().zip(up_pieces).zip(outputs).try_for_each(
                        |(
                            (piece, up_piece),
                            ProjectionOutput {
                                output_width,
                                output_rows,
                            },
                        )| {
                            self.push_launch(KernelLaunch::DenseProjection(Box::new(
                                DenseProjectionLaunch::LowRankUpdatedLinearRows(
                                    LowRankUpdatedLinearRows {
                                        linear_rows: LinearRows {
                                            input_rows: *input_rows,
                                            weight: *piece,
                                            row_count,
                                            input_column_count,
                                            output_column_count: output_width,
                                            output_rows: *output_rows,
                                        },
                                        low_rank_rows: *low_rank_rows,
                                        up_weight: *up_piece,
                                        rank: *rank,
                                        scale: *scale,
                                    },
                                ),
                            )))
                        },
                    )
                })
            }
            CudaProjectionAdaptation::Unadapted => pieces.iter().zip(outputs).try_for_each(
                |(
                    piece,
                    ProjectionOutput {
                        output_width,
                        output_rows,
                    },
                )| {
                    self.push_launch(KernelLaunch::DenseProjection(Box::new(
                        DenseProjectionLaunch::LinearRows(LinearRows {
                            input_rows: *input_rows,
                            weight: *piece,
                            row_count,
                            input_column_count,
                            output_column_count: output_width,
                            output_rows: *output_rows,
                        }),
                    )))
                },
            ),
        }
    }

    fn project_bf16_split_output(
        &self,
        input: ProjectionInput<'_>,
        weight: &CudaDeviceRegion,
        hidden_width: NonZeroU32,
        output_segments: ProjectionOutputSegments,
    ) -> Result<(), CudaForwardPassBuilderError> {
        self.push_launch(KernelLaunch::DenseProjection(Box::new(
            DenseProjectionLaunch::SplitOutputLinearRows(SplitOutputLinearRows {
                input_rows: *input.bf16_rows(),
                weight: *weight,
                row_count: ROUND_TOKENS,
                input_column_count: hidden_width,
                output_segments,
            }),
        )))
    }

    fn project_delta_net_beta_and_decay(
        &self,
        input: ProjectionInput<'_>,
        beta_and_decay: &CudaDeltaNetBetaAndDecayProjections,
        GatedDeltaNetLayout {
            beta_projection,
            decay_projection,
            ..
        }: &GatedDeltaNetLayout,
        DeltaRuleTokenGateInputs {
            decay_inputs,
            beta_inputs,
        }: DeltaRuleTokenGateInputs,
        hidden_width: NonZeroU32,
    ) -> Result<(), CudaForwardPassBuilderError> {
        match beta_and_decay {
            CudaDeltaNetBetaAndDecayProjections::BetaThenDecayRows {
                weight,
                output_column_count,
            } => self.push_launch(KernelLaunch::DenseProjection(Box::new(
                DenseProjectionLaunch::LinearRows(LinearRows {
                    input_rows: *input.bf16_rows(),
                    weight: *weight,
                    row_count: ROUND_TOKENS,
                    input_column_count: hidden_width,
                    output_column_count: *output_column_count,
                    output_rows: beta_inputs.rows,
                }),
            ))),
            CudaDeltaNetBetaAndDecayProjections::Separate { beta, decay } => {
                let project = |weights: &CudaProjectionWeights<1>,
                               ProjectionLayout { shape, .. }: &ProjectionLayout,
                               output_rows: &CudaDeviceRegion| {
                    self.project(
                        input,
                        weights,
                        ROUND_TOKENS,
                        hidden_width,
                        [ProjectionOutput {
                            output_width: shape.output_width,
                            output_rows,
                        }],
                    )
                };

                project(beta, beta_projection, &beta_inputs.rows)
                    .and_then(|()| project(decay, decay_projection, &decay_inputs.rows))
            }
        }
    }

    fn project_delta_net_inputs(
        &self,
        layout @ GatedDeltaNetLayout {
            query_key_value_projection,
            output_gate_projection,
            beta_projection,
            decay_projection,
            ..
        }: &GatedDeltaNetLayout,
        CudaDeltaNetRegions {
            workspace: delta_net,
            ..
        }: &CudaDeltaNetRegions,
        CudaDeltaNetWeightRegions {
            input_projections, ..
        }: &CudaDeltaNetWeightRegions,
        token_gate_inputs @ DeltaRuleTokenGateInputs {
            decay_inputs,
            beta_inputs,
        }: DeltaRuleTokenGateInputs,
        input: ProjectionInput<'_>,
        hidden_width: NonZeroU32,
    ) -> Result<(), CudaForwardPassBuilderError> {
        let [
            query_key_value_width,
            output_gate_width,
            beta_width,
            decay_width,
        ] = [
            query_key_value_projection,
            output_gate_projection,
            beta_projection,
            decay_projection,
        ]
        .map(|ProjectionLayout { shape, .. }| shape.output_width);

        let project = |weights: &CudaProjectionWeights<1>,
                       output_width: NonZeroU32,
                       output_rows: &CudaDeviceRegion| {
            self.project(
                input,
                weights,
                ROUND_TOKENS,
                hidden_width,
                [ProjectionOutput {
                    output_width,
                    output_rows,
                }],
            )
        };
        let project_beta_and_decay = |beta_and_decay: &CudaDeltaNetBetaAndDecayProjections| {
            self.project_delta_net_beta_and_decay(
                input,
                beta_and_decay,
                layout,
                token_gate_inputs,
                hidden_width,
            )
        };

        match input_projections {
            CudaDeltaNetInputProjections::Bf16Fused { weight } => self.project_bf16_split_output(
                input,
                weight,
                hidden_width,
                ProjectionOutputSegments::Four([
                    ProjectionOutputSegment {
                        output_column_count: query_key_value_width,
                        output_rows: delta_net.queries_keys_values,
                    },
                    ProjectionOutputSegment {
                        output_column_count: output_gate_width,
                        output_rows: delta_net.output_gates,
                    },
                    ProjectionOutputSegment {
                        output_column_count: beta_width,
                        output_rows: beta_inputs.rows,
                    },
                    ProjectionOutputSegment {
                        output_column_count: decay_width,
                        output_rows: decay_inputs.rows,
                    },
                ]),
            ),
            CudaDeltaNetInputProjections::Fp8E4m3QueryKeyValueAndOutputGateFused(
                fp8_e4m3_input_projections,
            ) => self.project_fp8_e4m3_delta_net_inputs(
                fp8_e4m3_input_projections,
                ProjectionOutputSegments::Two([
                    ProjectionOutputSegment {
                        output_column_count: query_key_value_width,
                        output_rows: delta_net.queries_keys_values,
                    },
                    ProjectionOutputSegment {
                        output_column_count: output_gate_width,
                        output_rows: delta_net.output_gates,
                    },
                ]),
                layout,
                token_gate_inputs,
                input,
                hidden_width,
            ),
            CudaDeltaNetInputProjections::Separate(separate_input_projections) => {
                let CudaDeltaNetSeparateInputProjections {
                    query_key_value,
                    output_gate,
                    beta_and_decay,
                    ..
                } = separate_input_projections.as_ref();

                project(
                    query_key_value,
                    query_key_value_width,
                    &delta_net.queries_keys_values,
                )
                .and_then(|()| project(output_gate, output_gate_width, &delta_net.output_gates))
                .and_then(|()| project_beta_and_decay(beta_and_decay))
            }
        }
    }

    fn project_delta_net_outputs(
        &self,
        GatedDeltaNetLayout {
            output_norm,
            output_projection,
            ..
        }: &GatedDeltaNetLayout,
        CudaDeltaNetRegions {
            layout:
                SharedDeltaNetLayout {
                    heads:
                        DeltaRuleHeadsLayout {
                            value_head_count,
                            value_head_dimension,
                            ..
                        },
                    ..
                },
            workspace: delta_net,
            ..
        }: &CudaDeltaNetRegions,
        CudaDeltaNetWeightRegions {
            norm_scale, output, ..
        }: &CudaDeltaNetWeightRegions,
        token_count: ForwardPassCountExpression,
    ) -> Result<(), CudaForwardPassBuilderError> {
        let workspace = &self.memory.workspace;

        self.push_launch(KernelLaunch::Normalization(
            NormalizationLaunch::GatedRmsNorm(GatedRmsNormRows {
                input_rows: delta_net.delta_outputs,
                gate_rows: delta_net.output_gates,
                scale: *norm_scale,
                epsilon: output_norm.epsilon,
                token_count,
                heads_per_token: *value_head_count,
                column_count: *value_head_dimension,
                output_rows: delta_net.normalized_outputs,
            }),
        ))
        .and_then(|()| {
            self.record_input_statistics(
                |&CudaCalibrationStatisticRegions {
                     token_mixer_output_projection_input,
                     ..
                 }| token_mixer_output_projection_input,
                &delta_net.normalized_outputs,
                output_projection.shape.input_width.columns(),
            )
        })
        .and_then(|()| {
            self.project_layout(
                &delta_net.normalized_outputs,
                output,
                output_projection,
                token_count,
                &workspace.mixed,
            )
        })
    }

    fn project_fp8_e4m3_delta_net_inputs(
        &self,
        CudaDeltaNetFp8E4m3InputProjections {
            query_key_value_and_output_gate,
            beta_and_decay,
        }: &CudaDeltaNetFp8E4m3InputProjections,
        query_key_value_and_output_gate_segments: ProjectionOutputSegments,
        layout: &GatedDeltaNetLayout,
        token_gate_inputs @ DeltaRuleTokenGateInputs { beta_inputs, .. }: DeltaRuleTokenGateInputs,
        input: ProjectionInput<'_>,
        hidden_width: NonZeroU32,
    ) -> Result<(), CudaForwardPassBuilderError> {
        match beta_and_decay {
            CudaDeltaNetBetaAndDecayProjections::BetaThenDecayRows {
                weight,
                output_column_count,
            } => self.project_fp8_e4m3_split_output_paired_with_bf16(
                input,
                query_key_value_and_output_gate,
                hidden_width,
                query_key_value_and_output_gate_segments,
                PairedBf16Projection {
                    input_rows: *input.bf16_rows(),
                    weight: *weight,
                    output_column_count: *output_column_count,
                    output_rows: beta_inputs.rows,
                },
            ),
            CudaDeltaNetBetaAndDecayProjections::Separate { .. } => self
                .project_fp8_e4m3_split_output(
                    input,
                    query_key_value_and_output_gate,
                    hidden_width,
                    query_key_value_and_output_gate_segments,
                )
                .and_then(|()| {
                    self.project_delta_net_beta_and_decay(
                        input,
                        beta_and_decay,
                        layout,
                        token_gate_inputs,
                        hidden_width,
                    )
                }),
        }
    }

    fn project_fp8_e4m3_split_output(
        &self,
        input: ProjectionInput<'_>,
        CudaFp8E4m3WeightRows {
            code_rows,
            output_channel_scales,
        }: &CudaFp8E4m3WeightRows,
        hidden_width: NonZeroU32,
        output_segments: ProjectionOutputSegments,
    ) -> Result<(), CudaForwardPassBuilderError> {
        self.ensure_fp8_e4m3_token_rows(input, ROUND_TOKENS, hidden_width)
            .and_then(|fp8_e4m3_token_rows| {
                self.push_launch(KernelLaunch::DenseProjection(Box::new(
                    DenseProjectionLaunch::Fp8E4m3SplitOutputLinearRows(
                        Fp8E4m3SplitOutputLinearRows {
                            input_rows: fp8_e4m3_token_rows,
                            weight: Fp8E4m3Weight {
                                code_rows: *code_rows,
                                output_channel_scales: *output_channel_scales,
                            },
                            row_count: ROUND_TOKENS,
                            input_column_count: hidden_width,
                            output_segments,
                        },
                    ),
                )))
            })
    }

    fn project_fp8_e4m3_split_output_paired_with_bf16(
        &self,
        input: ProjectionInput<'_>,
        CudaFp8E4m3WeightRows {
            code_rows,
            output_channel_scales,
        }: &CudaFp8E4m3WeightRows,
        hidden_width: NonZeroU32,
        output_segments: ProjectionOutputSegments,
        bf16: PairedBf16Projection,
    ) -> Result<(), CudaForwardPassBuilderError> {
        self.ensure_fp8_e4m3_token_rows(input, ROUND_TOKENS, hidden_width)
            .and_then(|fp8_e4m3_token_rows| {
                self.push_launch(KernelLaunch::DenseProjection(Box::new(
                    DenseProjectionLaunch::PairedFp8E4m3AndBf16Projections(
                        PairedFp8E4m3AndBf16Projections {
                            fp8_e4m3: Fp8E4m3SplitOutputLinearRows {
                                input_rows: fp8_e4m3_token_rows,
                                weight: Fp8E4m3Weight {
                                    code_rows: *code_rows,
                                    output_channel_scales: *output_channel_scales,
                                },
                                row_count: ROUND_TOKENS,
                                input_column_count: hidden_width,
                                output_segments,
                            },
                            bf16,
                        },
                    ),
                )))
            })
    }

    fn project_fused_gate_and_up(
        &self,
        weights: CudaMlpFusedGateAndUpWeights,
        input: ProjectionInput<'_>,
        hidden_width: NonZeroU32,
        intermediate_width: NonZeroU32,
        output_column_count: NonZeroU32,
    ) -> Result<(), CudaForwardPassBuilderError> {
        let gate_and_up_rows = self.memory.workspace.mlp_intermediates.gate_and_up;

        match weights {
            CudaMlpFusedGateAndUpWeights::Bf16 { weight } => {
                self.push_launch(KernelLaunch::DenseProjection(Box::new(
                    DenseProjectionLaunch::LinearRows(LinearRows {
                        input_rows: *input.bf16_rows(),
                        weight,
                        row_count: ROUND_TOKENS,
                        input_column_count: hidden_width,
                        output_column_count,
                        output_rows: gate_and_up_rows,
                    }),
                )))
            }
            CudaMlpFusedGateAndUpWeights::Nvfp4 {
                rows:
                    CudaNvfp4WeightRows {
                        packed_rows,
                        block_scale_rows,
                    },
                input_global_scale,
                accumulator_scales,
                input_row_bytes,
            } => self
                .ensure_nvfp4_quantized_rows(
                    input,
                    ROUND_TOKENS,
                    input_row_bytes,
                    input_global_scale,
                )
                .and_then(|nvfp4_quantized_rows| {
                    self.push_launch(KernelLaunch::DenseProjection(Box::new(
                        DenseProjectionLaunch::Nvfp4LinearRows(Nvfp4LinearRows {
                            input_rows: nvfp4_quantized_rows,
                            weight: Nvfp4Weight {
                                packed_rows,
                                block_scale_rows,
                            },
                            accumulator_scales,
                            output_columns_per_accumulator_scale: intermediate_width,
                            row_count: ROUND_TOKENS,
                            input_row_bytes,
                            output_column_count,
                            output_rows: gate_and_up_rows,
                        }),
                    )))
                }),
        }
    }

    fn project_gated_attention_inputs(
        &self,
        input: ProjectionInput<'_>,
        input_projections: &CudaGatedAttentionInputProjections,
        hidden_width: NonZeroU32,
        shape @ AttentionShape {
            query_width,
            key_value_width,
            ..
        }: AttentionShape,
    ) -> Result<(), CudaForwardPassBuilderError> {
        let attention = &self.memory.workspace.attention;

        match input_projections {
            CudaGatedAttentionInputProjections::Fp8E4m3Fused { weight } => self
                .project_fp8_e4m3_split_output(
                    input,
                    weight,
                    hidden_width,
                    ProjectionOutputSegments::Four([
                        ProjectionOutputSegment {
                            output_column_count: query_width,
                            output_rows: attention.queries,
                        },
                        ProjectionOutputSegment {
                            output_column_count: query_width,
                            output_rows: attention.gates,
                        },
                        ProjectionOutputSegment {
                            output_column_count: key_value_width,
                            output_rows: attention.keys,
                        },
                        ProjectionOutputSegment {
                            output_column_count: key_value_width,
                            output_rows: attention.values,
                        },
                    ]),
                ),
            CudaGatedAttentionInputProjections::Bf16Fused { weight } => self
                .project_bf16_split_output(
                    input,
                    weight,
                    hidden_width,
                    ProjectionOutputSegments::Four([
                        ProjectionOutputSegment {
                            output_column_count: query_width,
                            output_rows: attention.queries,
                        },
                        ProjectionOutputSegment {
                            output_column_count: query_width,
                            output_rows: attention.gates,
                        },
                        ProjectionOutputSegment {
                            output_column_count: key_value_width,
                            output_rows: attention.keys,
                        },
                        ProjectionOutputSegment {
                            output_column_count: key_value_width,
                            output_rows: attention.values,
                        },
                    ]),
                ),
            CudaGatedAttentionInputProjections::Separate(separate_input_projections) => self
                .project(
                    input,
                    &separate_input_projections.query,
                    ROUND_TOKENS,
                    hidden_width,
                    [
                        ProjectionOutput {
                            output_width: query_width,
                            output_rows: &attention.queries,
                        },
                        ProjectionOutput {
                            output_width: query_width,
                            output_rows: &attention.gates,
                        },
                    ],
                )
                .and_then(|()| {
                    self.project_attention_keys_and_values(
                        input,
                        separate_input_projections,
                        hidden_width,
                        shape,
                    )
                }),
        }
    }

    fn project_layout(
        &self,
        input_rows: &CudaDeviceRegion,
        weights: &CudaProjectionWeights<1>,
        ProjectionLayout {
            shape:
                ProjectionShape {
                    input_width,
                    output_width,
                    ..
                },
            ..
        }: &ProjectionLayout,
        row_count: ForwardPassCountExpression,
        output_rows: &CudaDeviceRegion,
    ) -> Result<(), CudaForwardPassBuilderError> {
        self.project(
            ProjectionInput::Bf16(input_rows),
            weights,
            row_count,
            input_width.columns(),
            [ProjectionOutput {
                output_width: *output_width,
                output_rows,
            }],
        )
    }

    fn project_nvfp4_quantized_rows<const PIECE_COUNT: usize>(
        &self,
        nvfp4_quantized_rows: Nvfp4ActivationRowsAndBlockScales,
        CudaNvfp4ProjectionWeights {
            pieces,
            accumulator_scale,
            input_row_bytes,
            ..
        }: &CudaNvfp4ProjectionWeights<PIECE_COUNT>,
        row_count: ForwardPassCountExpression,
        outputs: [ProjectionOutput<'_>; PIECE_COUNT],
    ) -> Result<(), CudaForwardPassBuilderError> {
        pieces.iter().zip(outputs).try_for_each(
            |(
                &CudaNvfp4WeightRows {
                    packed_rows,
                    block_scale_rows,
                },
                ProjectionOutput {
                    output_width,
                    output_rows,
                },
            )| {
                self.push_launch(KernelLaunch::DenseProjection(Box::new(
                    DenseProjectionLaunch::Nvfp4LinearRows(Nvfp4LinearRows {
                        input_rows: nvfp4_quantized_rows,
                        weight: Nvfp4Weight {
                            packed_rows,
                            block_scale_rows,
                        },
                        accumulator_scales: *accumulator_scale,
                        output_columns_per_accumulator_scale: output_width,
                        row_count,
                        input_row_bytes: *input_row_bytes,
                        output_column_count: output_width,
                        output_rows: *output_rows,
                    }),
                )))
            },
        )
    }

    fn projection_input_quantized_as<'region>(
        &self,
        input_rows: &'region CudaDeviceRegion,
        row_count: ForwardPassCountExpression,
        column_count: NonZeroU32,
        input_quantization: ProjectionInputQuantization,
    ) -> Result<ProjectionInput<'region>, CudaForwardPassBuilderError> {
        match input_quantization {
            ProjectionInputQuantization::Bf16 => Ok(ProjectionInput::Bf16(input_rows)),
            ProjectionInputQuantization::Fp8E4m3 => self
                .fp8_e4m3_token_rows_quantized_from(input_rows, row_count, column_count)
                .map(|fp8_e4m3_token_rows| ProjectionInput::Fp8E4m3 {
                    bf16_rows: input_rows,
                    fp8_e4m3_token_rows,
                }),
            ProjectionInputQuantization::Nvfp4 {
                input_global_scale,
                input_row_bytes,
            } => self
                .nvfp4_token_rows_quantized_from(
                    input_rows,
                    row_count,
                    input_row_bytes,
                    input_global_scale,
                )
                .map(|nvfp4_quantized_rows| ProjectionInput::Nvfp4 {
                    bf16_rows: input_rows,
                    nvfp4_quantized_rows,
                }),
        }
    }

    fn push_accumulate_running_absolute_maximum_of_rows(
        &self,
        rows: &CudaDeviceRegion,
        column_count: NonZeroU32,
        running_maximum: CudaDeviceRegion,
    ) -> Result<(), CudaForwardPassBuilderError> {
        self.push_launch(KernelLaunch::QuantizationCalibration(
            QuantizationCalibrationLaunch::AccumulateRunningAbsoluteMaximum(
                AccumulateRunningAbsoluteMaximumOfRows {
                    rows: *rows,
                    row_count: ROUND_TOKENS,
                    column_count,
                    running_maximum,
                },
            ),
        ))
    }

    fn push_decoder_stack(
        &self,
        layers: &CudaDecoderStackRegions,
        final_norm: &CudaRmsNormRegions,
        hidden_width: NonZeroU32,
        attention_shape: AttentionShape,
    ) -> Result<(), CudaForwardPassBuilderError> {
        match layers {
            CudaDecoderStackRegions::FullAttention(layers) => self
                .push_decoder_stack_with_token_mixer(
                    layers,
                    final_norm,
                    hidden_width,
                    &TokenMixerSteps {
                        input_quantization: &|CudaFullAttentionRegions {
                                                  input_projections,
                                                  ..
                                              }| {
                            input_projections.projection_input_quantization
                        },
                        mix_tokens: &|token_mixer, input| {
                            self.mix_full_attention(
                                token_mixer,
                                input,
                                hidden_width,
                                attention_shape,
                            )
                        },
                    },
                ),
            CudaDecoderStackRegions::Hybrid(CudaHybridStackRegions { delta_net, layers }) => self
                .push_decoder_stack_with_token_mixer(
                    layers,
                    final_norm,
                    hidden_width,
                    &TokenMixerSteps {
                        input_quantization: &Self::hybrid_token_mixer_input_quantization,
                        mix_tokens: &|token_mixer, input| {
                            self.mix_hybrid_token_mixer(
                                token_mixer,
                                input,
                                hidden_width,
                                attention_shape,
                                delta_net,
                            )
                        },
                    },
                ),
        }
    }

    fn push_decoder_stack_with_token_mixer<TTokenMixer>(
        &self,
        layers: &[CudaLayerRegions<TTokenMixer>],
        final_norm: &CudaRmsNormRegions,
        hidden_width: NonZeroU32,
        &TokenMixerSteps {
            input_quantization,
            mix_tokens,
        }: &TokenMixerSteps<'_, TTokenMixer>,
    ) -> Result<(), CudaForwardPassBuilderError> {
        let workspace = &self.memory.workspace;

        layers
            .iter()
            .try_fold(
                ResidualStreamState::NothingPending,
                |residual_stream_state, layer| {
                    self.normalize_residual_stream(
                        residual_stream_state,
                        &layer.input_norm,
                        hidden_width,
                        &workspace.normalized,
                        input_quantization(&layer.token_mixer),
                    )
                    .and_then(|input| {
                        self.record_input_statistics(
                            |&CudaCalibrationStatisticRegions {
                                 token_mixer_input, ..
                             }| token_mixer_input,
                            &workspace.normalized,
                            hidden_width,
                        )
                        .map(|()| input)
                    })
                    .and_then(|input| self.push_layer(layer, input, hidden_width, mix_tokens))
                    .map(|()| ResidualStreamState::MlpOutputPending)
                },
            )
            .and_then(|residual_stream_state| {
                self.normalize_residual_stream(
                    residual_stream_state,
                    final_norm,
                    hidden_width,
                    &workspace.final_hidden,
                    ProjectionInputQuantization::Bf16,
                )
            })
            .map(|_| ())
    }

    fn push_delta_rule(
        &self,
        CudaDeltaNetRegions {
            layout:
                SharedDeltaNetLayout {
                    heads:
                        DeltaRuleHeadsLayout {
                            query_key_head_count,
                            query_key_head_dimension,
                            value_head_count,
                            value_head_dimension,
                        },
                    l2_norm_epsilon,
                    ..
                },
            widths:
                DeltaNetWidths {
                    queries_or_keys,
                    queries_and_keys,
                    queries_keys_values,
                    ..
                },
            query_scale,
            workspace: delta_net,
            ..
        }: &CudaDeltaNetRegions,
        convolution_and_token_gates: &ConvolveChannelsAndDeriveTokenGates<
            ForwardPassCountExpression,
        >,
        CudaRecurrentStateFragmentIndices {
            first_delta_rule_head,
            first_open_chunk_rows,
            first_open_chunk_keys,
            ..
        }: CudaRecurrentStateFragmentIndices,
    ) -> Result<(), CudaForwardPassBuilderError> {
        let convolved_columns = |first_column: u32| TokenRowColumns {
            rows: delta_net.convolved_queries_keys_values,
            row_column_count: *queries_keys_values,
            first_column,
        };
        let chunk_coefficients = DeltaRuleChunkCoefficients {
            residual_weights: delta_net.chunk_residual_weights,
            query_coefficients: delta_net.chunk_query_coefficients,
            decays_to_chunk_end: delta_net.decays_to_chunk_end,
            decays_since_chunk_start: delta_net.decays_since_chunk_start,
        };
        let token_positions = self.memory.workspace.metadata.token_positions;

        self.recurrent_state_fragments(first_delta_rule_head)
            .map(|fragments| DeltaRuleStates {
                fragments,
                first_open_chunk_rows_fragment: first_open_chunk_rows,
                first_open_chunk_keys_fragment: first_open_chunk_keys,
                value_head_count: *value_head_count,
                query_key_head_count: *query_key_head_count,
                key_dimension: *query_key_head_dimension,
                value_dimension: *value_head_dimension,
            })
            .and_then(|states| {
                self.push_delta_rule_input_launches(&DeriveDeltaRuleInputs {
                    convolution_and_token_gates: *convolution_and_token_gates,
                    head_normalization_and_chunk_coefficients:
                        NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients {
                            query_columns: convolved_columns(0),
                            first_key_column: queries_or_keys.get(),
                            token_gates: delta_net.token_gates,
                            token_positions,
                            token_count: ROUND_TOKENS,
                            sequences: self.slotted_sequences(),
                            chunks: SegmentChunks {
                                chunks: self.memory.workspace.metadata.delta_rule_chunks,
                                chunk_count: ForwardPassCountExpression::DeltaRuleChunks,
                            },
                            states,
                            normalization: DeltaRuleHeadNormalization {
                                epsilon: *l2_norm_epsilon,
                                query_scale: *query_scale,
                            },
                            normalized_queries: delta_net.normalized_queries,
                            normalized_keys: delta_net.normalized_keys,
                            chunk_coefficients,
                        },
                })
                .and_then(|()| {
                    self.push_launch(KernelLaunch::GatedDeltaRule(
                        GatedDeltaRuleLaunch::GatedDeltaRuleHeads(GatedDeltaRuleHeads {
                            token_inputs: DeltaRuleTokenInputs {
                                queries: delta_net.normalized_queries,
                                keys: delta_net.normalized_keys,
                                values: convolved_columns(queries_and_keys.get()),
                                token_gates: delta_net.token_gates,
                                token_positions,
                                token_count: ROUND_TOKENS,
                            },
                            chunk_coefficients,
                            sequences: self.slotted_sequences(),
                            states,
                            mid_segment_snapshot_saves: self.mid_segment_snapshot_saves(),
                            outputs: delta_net.delta_outputs,
                        }),
                    ))
                })
            })
    }

    fn push_delta_rule_input_launches(
        &self,
        arguments: &DeriveDeltaRuleInputs<ForwardPassCountExpression>,
    ) -> Result<(), CudaForwardPassBuilderError> {
        self.launch_list_builder
            .borrow_mut()
            .push_delta_rule_input_launches(*arguments)
            .map_err(CudaForwardPassBuilderError::KernelLaunchInvalidAtStepCapacity)
    }

    fn push_expert_projections(
        &self,
        CudaMixtureOfExpertsRegions {
            expert_widths:
                ExpertProjectionWidths {
                    intermediate: expert_intermediate_width,
                    ..
                },
            expert_gate_and_up_projections,
            expert_down_projections,
            expert_input_global_scales:
                CudaNvfp4ExpertInputGlobalScaleRegions {
                    gate_and_up: gate_and_up_input_global_scale,
                    down_per_expert: down_input_global_scales,
                },
            ..
        }: &CudaMixtureOfExpertsRegions,
        input: ProjectionInput<'_>,
        routing_with_shared_expert: ExpertRouting,
        assignment_rows: ForwardPassCountExpression,
    ) -> Result<(), CudaForwardPassBuilderError> {
        let workspace = &self.memory.workspace.mixture_of_experts;
        let expert_projection =
            |input_rows: Nvfp4ExpertInputRows<ForwardPassCountExpression>,
             &CudaNvfp4ExpertWeightRegions {
                 packed_rows,
                 block_scale_rows,
                 accumulator_scales,
                 output_column_count,
                 output_columns_per_accumulator_scale,
                 input_row_bytes,
             }: &CudaNvfp4ExpertWeightRegions,
             output_rows: CudaDeviceRegion| {
                self.push_launch(KernelLaunch::RoutedExperts(
                    RoutedExpertsLaunch::Nvfp4ExpertLinearRows(Nvfp4ExpertLinearRows {
                        input_rows,
                        weights: Nvfp4ExpertWeights {
                            packed_rows,
                            block_scale_rows,
                            accumulator_scales,
                            output_columns_per_accumulator_scale,
                        },
                        routing: routing_with_shared_expert,
                        expert_tiles: self.expert_tiles(),
                        assignment_count: assignment_rows,
                        input_row_bytes,
                        output_column_count,
                        output_rows,
                    }),
                ))
            };
        let gate_and_up_columns = |first_column: u32| TokenRowColumns {
            rows: workspace.expert_gate_and_up_outputs,
            row_column_count: expert_gate_and_up_projections.output_column_count,
            first_column,
        };
        let CudaNvfp4InputRegions {
            packed_code_rows: down_packed_code_rows,
            block_scale_rows: down_block_scale_rows,
        } = workspace.expert_down_inputs;
        let down_inputs = Nvfp4ActivationRowsAndBlockScales {
            packed_code_rows: down_packed_code_rows,
            block_scale_rows: down_block_scale_rows,
        };

        self.ensure_nvfp4_quantized_rows(
            input,
            ROUND_TOKENS,
            expert_gate_and_up_projections.input_row_bytes,
            *gate_and_up_input_global_scale,
        )
        .and_then(|token_rows| {
            expert_projection(
                Nvfp4ExpertInputRows::TokenRows {
                    token_rows,
                    token_count: ROUND_TOKENS,
                    grouped_row_token_indices: workspace.grouped_row_token_indices,
                },
                expert_gate_and_up_projections,
                workspace.expert_gate_and_up_outputs,
            )
        })
        .and_then(|()| {
            self.push_launch(KernelLaunch::RoutedExperts(
                RoutedExpertsLaunch::SwigluAndQuantizeNvfp4GroupedRows(
                    SwigluAndQuantizeNvfp4GroupedRows {
                        gate: gate_and_up_columns(0),
                        up: gate_and_up_columns(expert_intermediate_width.columns().get()),
                        row_bytes: expert_down_projections.input_row_bytes,
                        expert_down_input_global_scales: *down_input_global_scales,
                        routing: routing_with_shared_expert,
                        expert_tiles: self.expert_tiles(),
                        assignment_count: assignment_rows,
                        quantized_rows: down_inputs,
                    },
                ),
            ))
        })
        .and_then(|()| {
            expert_projection(
                Nvfp4ExpertInputRows::GroupedRows(down_inputs),
                expert_down_projections,
                workspace.expert_outputs,
            )
        })
    }

    fn push_launch(
        &self,
        launch: KernelLaunch<ForwardPassCountExpression>,
    ) -> Result<(), CudaForwardPassBuilderError> {
        self.launch_list_builder
            .borrow_mut()
            .push(launch)
            .map_err(CudaForwardPassBuilderError::KernelLaunchInvalidAtStepCapacity)
    }

    fn push_layer<TTokenMixer>(
        &self,
        CudaLayerRegions {
            token_mixer,
            post_attention_norm,
            mlp,
            ..
        }: &CudaLayerRegions<TTokenMixer>,
        token_mixer_input: ProjectionInput<'_>,
        hidden_width: NonZeroU32,
        mix_tokens: &dyn Fn(
            &TTokenMixer,
            ProjectionInput<'_>,
        ) -> Result<(), CudaForwardPassBuilderError>,
    ) -> Result<(), CudaForwardPassBuilderError> {
        let workspace = &self.memory.workspace;

        mix_tokens(token_mixer, token_mixer_input)
            .and_then(|()| {
                self.add_rms_norm(
                    post_attention_norm,
                    ResidualAdditionRows {
                        residual: workspace.hidden,
                        branch: workspace.mixed,
                        sum: workspace.residual,
                    },
                    hidden_width,
                    &workspace.normalized,
                    Self::mlp_input_quantization(mlp),
                )
            })
            .and_then(|mlp_input| {
                self.record_input_statistics(
                    |&CudaCalibrationStatisticRegions {
                         gate_and_up_projection_input,
                         ..
                     }| gate_and_up_projection_input,
                    &workspace.normalized,
                    hidden_width,
                )
                .map(|()| mlp_input)
            })
            .and_then(|mlp_input| match mlp {
                CudaMlpRegions::MixtureOfExperts(mixture_of_experts) => self
                    .reject_unsupported_calibration_statistics(
                        CudaForwardPassBuilderError::CalibrationStatisticsUnsupportedForMixtureOfExperts,
                    )
                    .and_then(|()| {
                        self.push_mixture_of_experts(
                            mixture_of_experts,
                            mlp_input,
                            hidden_width,
                            &workspace.mixed,
                        )
                    }),
                CudaMlpRegions::Swiglu(swiglu) => {
                    self.push_swiglu_mlp(swiglu, mlp_input, hidden_width, &workspace.mixed)
                }
            })
    }

    fn push_mixture_of_experts(
        &self,
        mixture_of_experts: &CudaMixtureOfExpertsRegions,
        input: ProjectionInput<'_>,
        hidden_width: NonZeroU32,
        output_rows: &CudaDeviceRegion,
    ) -> Result<(), CudaForwardPassBuilderError> {
        let routing = ExpertRouting {
            expert_count: mixture_of_experts.routed_expert_count,
            experts_per_token: mixture_of_experts.routed_experts_per_token,
        };
        let routing_with_shared_expert = ExpertRouting {
            expert_count: mixture_of_experts.routed_and_shared_expert_count,
            experts_per_token: mixture_of_experts.routed_and_shared_experts_per_token,
        };
        let assignment_rows = ForwardPassCountExpression::TokensMultipliedBy(
            mixture_of_experts.routed_and_shared_experts_per_token,
        );

        self.route_expert_assignments(
            mixture_of_experts,
            routing,
            routing_with_shared_expert,
            hidden_width,
        )
        .and_then(|()| {
            self.push_expert_projections(
                mixture_of_experts,
                input,
                routing_with_shared_expert,
                assignment_rows,
            )
        })
        .and_then(|()| {
            self.combine_expert_outputs(routing_with_shared_expert, hidden_width, output_rows)
        })
    }

    fn push_swiglu_and_down_projection(
        &self,
        gate: TokenRowColumns,
        up: TokenRowColumns,
        intermediate_width: NonZeroU32,
        down_weight: &CudaProjectionWeights<1>,
        down_layout: &ProjectionLayout,
        output_rows: &CudaDeviceRegion,
    ) -> Result<(), CudaForwardPassBuilderError> {
        let swiglu_rows = self.memory.workspace.mlp_intermediates.swiglu;

        match down_weight {
            CudaProjectionWeights::Nvfp4(nvfp4_weights) => {
                let quantized_rows = self.nvfp4_quantized_rows();

                self.reject_unsupported_calibration_statistics(
                    CudaForwardPassBuilderError::CalibrationStatisticsUnsupportedAtNvfp4DownProjectionInput,
                )
                .and_then(|()| {
                    self.push_launch(KernelLaunch::Swiglu(SwigluLaunch::SwigluAndQuantizeNvfp4Rows(
                        SwigluAndQuantizeNvfp4Rows {
                            gate,
                            up,
                            token_count: ROUND_TOKENS,
                            row_bytes: nvfp4_weights.input_row_bytes,
                            input_global_scale: nvfp4_weights.input_global_scale,
                            quantized_rows,
                        },
                    )))
                })
                .and_then(|()| {
                    self.project_nvfp4_quantized_rows(
                        quantized_rows,
                        nvfp4_weights,
                        ROUND_TOKENS,
                        [ProjectionOutput {
                            output_width: down_layout.shape.output_width,
                            output_rows,
                        }],
                    )
                })
            }
            CudaProjectionWeights::Bf16(_) | CudaProjectionWeights::Fp8E4m3(_) => self
                .push_launch(KernelLaunch::Swiglu(SwigluLaunch::SwigluRows(SwigluRows {
                    gate,
                    up,
                    token_count: ROUND_TOKENS,
                    column_count: intermediate_width,
                    output_rows: swiglu_rows,
                })))
                .and_then(|()| {
                    self.record_input_statistics(
                        |&CudaCalibrationStatisticRegions {
                             down_projection_input,
                             ..
                         }| down_projection_input,
                        &swiglu_rows,
                        intermediate_width,
                    )
                })
                .and_then(|()| {
                    self.project_layout(
                        &swiglu_rows,
                        down_weight,
                        down_layout,
                        ROUND_TOKENS,
                        output_rows,
                    )
                }),
        }
    }

    fn push_swiglu_mlp(
        &self,
        CudaSwigluMlpRegions {
            layout:
                SwigluMlpLayout {
                    gate,
                    down: down_layout,
                    ..
                },
            weights:
                CudaMlpWeightRegions {
                    gate_and_up,
                    down: down_weight,
                },
        }: &CudaSwigluMlpRegions,
        input: ProjectionInput<'_>,
        hidden_width: NonZeroU32,
        output_rows: &CudaDeviceRegion,
    ) -> Result<(), CudaForwardPassBuilderError> {
        let CudaMlpIntermediateRegions {
            gate_and_up: gate_and_up_rows,
            separate_gate: gate_rows,
            separate_up: up_rows,
            ..
        } = self.memory.workspace.mlp_intermediates;
        let intermediate_width = gate.shape.output_width;
        let swiglu_and_project_down = |gate: TokenRowColumns, up: TokenRowColumns| {
            self.push_swiglu_and_down_projection(
                gate,
                up,
                intermediate_width,
                down_weight,
                down_layout,
                output_rows,
            )
        };
        let intermediate_columns = |rows: CudaDeviceRegion| TokenRowColumns {
            rows,
            row_column_count: intermediate_width,
            first_column: 0,
        };

        match gate_and_up {
            CudaMlpGateAndUpWeights::Fused {
                weights,
                output_column_count,
            } => {
                let gate_and_up_columns = |first_column: u32| TokenRowColumns {
                    rows: gate_and_up_rows,
                    row_column_count: *output_column_count,
                    first_column,
                };

                self.project_fused_gate_and_up(
                    *weights,
                    input,
                    hidden_width,
                    intermediate_width,
                    *output_column_count,
                )
                .and_then(|()| {
                    swiglu_and_project_down(
                        gate_and_up_columns(0),
                        gate_and_up_columns(intermediate_width.get()),
                    )
                })
            }
            CudaMlpGateAndUpWeights::Separate(separate) => {
                let CudaMlpSeparateGateAndUpWeights {
                    gate: gate_weight,
                    up: up_weight,
                    ..
                } = separate.as_ref();
                let project = |weights: &CudaProjectionWeights<1>,
                               output_rows: &CudaDeviceRegion| {
                    self.project(
                        input,
                        weights,
                        ROUND_TOKENS,
                        hidden_width,
                        [ProjectionOutput {
                            output_width: intermediate_width,
                            output_rows,
                        }],
                    )
                };

                project(gate_weight, &gate_rows)
                    .and_then(|()| project(up_weight, &up_rows))
                    .and_then(|()| {
                        swiglu_and_project_down(
                            intermediate_columns(gate_rows),
                            intermediate_columns(up_rows),
                        )
                    })
            }
        }
    }

    fn record_input_statistics(
        &self,
        input_statistics: fn(
            &CudaCalibrationStatisticRegions,
        ) -> CudaProjectionInputStatisticRegions,
        rows: &CudaDeviceRegion,
        column_count: NonZeroU32,
    ) -> Result<(), CudaForwardPassBuilderError> {
        match self.forward_pass_purpose {
            CudaForwardPassPurpose::CalibrationStatistics { statistics, .. } => {
                let CudaProjectionInputStatisticRegions {
                    gram,
                    absolute_maximum,
                } = input_statistics(statistics);

                self.push_launch(KernelLaunch::QuantizationCalibration(
                    QuantizationCalibrationLaunch::AccumulateGram(
                        AccumulateUpperTriangleOfColumnGram {
                            rows: *rows,
                            row_count: ROUND_TOKENS,
                            column_count,
                            gram,
                        },
                    ),
                ))
                .and_then(|()| {
                    self.push_accumulate_running_absolute_maximum_of_rows(
                        rows,
                        column_count,
                        absolute_maximum,
                    )
                })
            }
            CudaForwardPassPurpose::Serving
            | CudaForwardPassPurpose::ActivationStoreAdvanceToNextLayer { .. } => Ok(()),
        }
    }

    fn record_key_and_value_absolute_maxima(
        &self,
        key_value_width: NonZeroU32,
    ) -> Result<(), CudaForwardPassBuilderError> {
        let attention = &self.memory.workspace.attention;

        match self.forward_pass_purpose {
            CudaForwardPassPurpose::CalibrationStatistics { statistics, .. } => self
                .push_accumulate_running_absolute_maximum_of_rows(
                    &attention.normalized_keys,
                    key_value_width,
                    statistics.key_absolute_maximum,
                )
                .and_then(|()| {
                    self.push_accumulate_running_absolute_maximum_of_rows(
                        &attention.values,
                        key_value_width,
                        statistics.value_absolute_maximum,
                    )
                }),
            CudaForwardPassPurpose::Serving
            | CudaForwardPassPurpose::ActivationStoreAdvanceToNextLayer { .. } => Ok(()),
        }
    }

    fn recurrent_state_fragments(
        &self,
        first_fragment: u32,
    ) -> Result<RecurrentStateFragments, CudaForwardPassBuilderError> {
        NonZeroU32::new(self.memory.recurrent_state_fragment_map.fragment_count)
            .ok_or(CudaForwardPassBuilderError::DeltaNetDecoderWithoutRecurrentStateFragments)
            .map(|fragments_per_sequence_slot| RecurrentStateFragments {
                addresses: self.memory.workspace.recurrent_state_fragment_addresses,
                sequence_slot_count: self.sequence_slot_count,
                fragments_per_sequence_slot,
                first_fragment,
            })
    }

    const fn reject_unsupported_calibration_statistics(
        &self,
        rejection: CudaForwardPassBuilderError,
    ) -> Result<(), CudaForwardPassBuilderError> {
        match self.forward_pass_purpose {
            CudaForwardPassPurpose::CalibrationStatistics { .. } => Err(rejection),
            CudaForwardPassPurpose::Serving
            | CudaForwardPassPurpose::ActivationStoreAdvanceToNextLayer { .. } => Ok(()),
        }
    }

    fn rms_norm(
        &self,
        CudaRmsNormRegions { layout, scale }: &CudaRmsNormRegions,
        input_rows: &CudaDeviceRegion,
        row_count: ForwardPassCountExpression,
        column_count: NonZeroU32,
        output_rows: &CudaDeviceRegion,
    ) -> Result<(), CudaForwardPassBuilderError> {
        self.rms_norm_rows(
            input_rows,
            scale,
            layout.epsilon,
            row_count,
            column_count,
            output_rows,
        )
    }

    fn rms_norm_rows(
        &self,
        input_rows: &CudaDeviceRegion,
        scale: &CudaDeviceRegion,
        epsilon: f64,
        row_count: ForwardPassCountExpression,
        column_count: NonZeroU32,
        output_rows: &CudaDeviceRegion,
    ) -> Result<(), CudaForwardPassBuilderError> {
        self.push_launch(KernelLaunch::Normalization(NormalizationLaunch::RmsNorm(
            RmsNormRows {
                input_rows: *input_rows,
                scale: *scale,
                epsilon,
                token_count: row_count,
                column_count,
                output_rows: *output_rows,
            },
        )))
    }

    fn route_expert_assignments(
        &self,
        CudaMixtureOfExpertsRegions {
            router_and_shared_expert_gate,
            ..
        }: &CudaMixtureOfExpertsRegions,
        routing: ExpertRouting,
        routing_with_shared_expert: ExpertRouting,
        hidden_width: NonZeroU32,
    ) -> Result<(), CudaForwardPassBuilderError> {
        let normalized = self.memory.workspace.normalized;
        let workspace = &self.memory.workspace.mixture_of_experts;
        let logit_columns = |first_column: u32| TokenRowColumns {
            rows: workspace.router_and_shared_expert_gate_logits,
            row_column_count: routing_with_shared_expert.expert_count,
            first_column,
        };

        self.push_launch(KernelLaunch::DenseProjection(Box::new(
            DenseProjectionLaunch::RouterLogitRows(LinearRows {
                input_rows: normalized,
                weight: *router_and_shared_expert_gate,
                row_count: ROUND_TOKENS,
                input_column_count: hidden_width,
                output_column_count: routing_with_shared_expert.expert_count,
                output_rows: workspace.router_and_shared_expert_gate_logits,
            }),
        )))
        .and_then(|()| {
            self.push_launch(KernelLaunch::RoutedExperts(
                RoutedExpertsLaunch::RouteTokens(RouteTokens {
                    router_logits: logit_columns(0),
                    shared_expert_gate_logits: logit_columns(routing.expert_count.get()),
                    routing,
                    token_count: ROUND_TOKENS,
                    token_experts: workspace.token_experts,
                    token_expert_routing_weights: workspace.token_expert_routing_weights,
                }),
            ))
        })
        .and_then(|()| {
            self.push_launch(KernelLaunch::RoutedExperts(
                RoutedExpertsLaunch::GroupExpertAssignments(GroupExpertAssignments {
                    token_experts: workspace.token_experts,
                    routing: routing_with_shared_expert,
                    token_count: ROUND_TOKENS,
                    grouped_row_token_indices: workspace.grouped_row_token_indices,
                    assignment_grouped_row_indices: workspace.assignment_grouped_row_indices,
                    expert_tiles: self.expert_tiles(),
                }),
            ))
        })
    }

    const fn slotted_sequences(&self) -> SlottedSequences<ForwardPassCountExpression> {
        let metadata = &self.memory.workspace.metadata;

        SlottedSequences {
            token_starts: metadata.sequence_token_starts,
            token_counts: metadata.sequence_token_counts,
            sequence_slots: metadata.sequence_slots,
            sequence_count: ForwardPassCountExpression::Sequences,
        }
    }

    fn write_and_attend(
        &self,
        CudaKeyValueRegions {
            keys,
            values,
            scales,
        }: &CudaKeyValueRegions,
    ) -> Result<(), CudaForwardPassBuilderError> {
        let workspace = &self.memory.workspace;
        let attention = &workspace.attention;
        let metadata = &workspace.metadata;
        let CudaAttentionRegions {
            layout:
                AttentionLayout {
                    heads:
                        AttentionHeadsLayout {
                            query_head_count,
                            key_value_head_count,
                            head_dimension,
                        },
                    ..
                },
            score_scale,
            ..
        } = &self.memory.attention;
        let kv_cells = KvCells {
            key_cells: keys.pool_starting_at_slice_of_page_zero,
            value_cells: values.pool_starting_at_slice_of_page_zero,
            kv_page_count: self.memory.kv_page_pool.kv_page_count,
            elements_per_kv_page: self.memory.kv_page_pool.elements_per_kv_page,
            tokens_per_page: self.memory.kv_page_pool.tokens_per_kv_page,
            key_value_head_count: *key_value_head_count,
            head_dimension: *head_dimension,
            element: match *scales {
                CudaKvCacheScaleRegions::UnscaledBf16 => KvCacheElement::Bf16,
                CudaKvCacheScaleRegions::StaticallyScaledFp8E4m3 {
                    key_scale,
                    value_scale,
                } => KvCacheElement::Fp8E4m3(StaticKvCacheScales {
                    key_scale,
                    value_scale,
                }),
            },
        };

        let token_key_ranges = TokenKeyRanges {
            page_table: self.memory.workspace.kv_page_tables,
            page_table_entry_count: ForwardPassCountExpression::Fixed(
                self.kv_page_table_entry_count,
            ),
            token_page_table_offsets: metadata.token_page_table_offsets,
            token_positions: metadata.token_positions,
        };

        self.push_launch(KernelLaunch::PagedAttention(
            PagedAttentionLaunch::WriteKvCells(WriteKvCells {
                new_keys: attention.normalized_keys,
                new_values: attention.values,
                token_count: ROUND_TOKENS,
                kv_cells,
                token_key_ranges,
            }),
        ))
        .and_then(|()| {
            self.push_launch(KernelLaunch::PagedAttention(
                PagedAttentionLaunch::AttendHeads(AttendHeads {
                    queries: attention.normalized_queries,
                    query_head_count: *query_head_count,
                    token_count: ROUND_TOKENS,
                    query_tiles: metadata.attention_query_tiles,
                    query_tile_count: ForwardPassCountExpression::AttentionQueryTiles,
                    kv_cells,
                    token_key_ranges,
                    scale: *score_scale,
                    key_splits: AttentionKeySplits {
                        partial_weighted_values: attention.key_split_partial_weighted_values,
                        partial_score_maxima: attention.key_split_partial_score_maxima,
                        partial_weight_sums: attention.key_split_partial_weight_sums,
                        fold_counters: attention.key_split_fold_counters,
                        token_key_split_offsets: metadata.token_key_split_offsets,
                        record_capacity: self.attention_key_split_record_capacity,
                        key_split_thread_blocks_per_token:
                            ForwardPassCountExpression::AttentionKeySplitThreadBlocksPerToken,
                    },
                    output: attention.attended,
                }),
            ))
        })
    }
}
