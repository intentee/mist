use std::num::NonZeroU32;

use mist_cuda_activation_quantization_kernels::activation_quantization_launch::ActivationQuantizationLaunch;
use mist_cuda_activation_quantization_kernels::quantize_nvfp4_token_rows::QuantizeNvfp4TokenRows;
use mist_cuda_dense_projection_kernels::dense_projection_launch::DenseProjectionLaunch;
use mist_cuda_dense_projection_kernels::linear_rows::LinearRows;
use mist_cuda_dense_projection_kernels::projection_output_segment::ProjectionOutputSegment;
use mist_cuda_dense_projection_kernels::projection_output_segments::ProjectionOutputSegments;
use mist_cuda_dense_projection_kernels::split_output_linear_rows::SplitOutputLinearRows;
use mist_cuda_dense_projection_kernels::vocabulary_logit_projection::VocabularyLogitProjection;
use mist_cuda_dependent_launch::dependent_launch::DependentLaunch;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_driver_api::cuda_stream::CudaStream;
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
use mist_cuda_gated_delta_rule_kernels::normalize_delta_rule_heads_and_derive_chunk_coefficients::NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients;
use mist_cuda_gated_delta_rule_kernels::recurrent_state_fragments::RecurrentStateFragments;
use mist_cuda_gated_delta_rule_kernels::segment_chunks::SegmentChunks;
use mist_cuda_gated_delta_rule_kernels::slotted_sequences::SlottedSequences;
use mist_cuda_kernel_buffer_argument_checks::token_row_columns::TokenRowColumns;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_logit_argmax_kernels::highest_vocabulary_logit_rows::HighestVocabularyLogitRows;
use mist_cuda_logit_sampling_kernels::sample_logit_rows::SampleLogitRows;
use mist_cuda_normalization_kernels::gated_rms_norm_rows::GatedRmsNormRows;
use mist_cuda_normalization_kernels::normalization_launch::NormalizationLaunch;
use mist_cuda_quantized_activation_row_formats::nvfp4_activation_rows_and_block_scales::Nvfp4ActivationRowsAndBlockScales;
use mist_cuda_qwen4_hyper_connection_kernels::expand_hyper_streams::ExpandHyperStreams;
use mist_cuda_qwen4_hyper_connection_kernels::grouped_zero_centered_rms_norm_rows::GroupedZeroCenteredRmsNormRows;
use mist_cuda_qwen4_hyper_connection_kernels::hyper_stream_inject::HyperStreamInject;
use mist_cuda_qwen4_hyper_connection_kernels::hyper_stream_mix_from_logits::HyperStreamMixFromLogits;
use mist_cuda_qwen4_hyper_connection_kernels::qwen4_hyper_connection_launch::Qwen4HyperConnectionLaunch;
use mist_cuda_qwen4_hyper_connection_kernels::scale_silu_rows::ScaleSiluRows;
use mist_cuda_qwen4_moe_kernels::add_gated_shared_expert::AddGatedSharedExpert;
use mist_cuda_qwen4_moe_kernels::bf16_expert_linear_gathering_rows::Bf16ExpertLinearGatheringRows;
use mist_cuda_qwen4_moe_kernels::bf16_expert_linear_grouped_rows::Bf16ExpertLinearGroupedRows;
use mist_cuda_qwen4_moe_kernels::qwen4_moe_launch::Qwen4MoeLaunch;
use mist_cuda_qwen4_moe_kernels::route_tokens_with_shared_gate::RouteTokensWithSharedGate;
use mist_cuda_qwen4_ple_kernels::dequantize_fp8_ngram_rows::DequantizeFp8NgramRows;
use mist_cuda_qwen4_ple_kernels::dilated_conv1d_silu_add::DilatedConv1dSiluAdd;
use mist_cuda_qwen4_ple_kernels::qwen4_ple_launch::Qwen4PleLaunch;
use mist_cuda_qwen4_ple_kernels::signed_sqrt_gate::SignedSqrtGate;
use mist_cuda_qwen4_sparse_attention_kernels::compress_index_keys::CompressIndexKeys;
use mist_cuda_qwen4_sparse_attention_kernels::prepare_index_queries::PrepareIndexQueries;
use mist_cuda_qwen4_sparse_attention_kernels::prepare_qkv_and_write_kv_pages::PrepareQkvAndWriteKvPages;
use mist_cuda_qwen4_sparse_attention_kernels::qwen4_sparse_attention_launch::Qwen4SparseAttentionLaunch;
use mist_cuda_qwen4_sparse_attention_kernels::score_and_select_key_blocks::ScoreAndSelectKeyBlocks;
use mist_cuda_qwen4_sparse_attention_kernels::sparse_attend_and_gate::SparseAttendAndGate;
use mist_cuda_routed_experts_kernels::combine_expert_outputs::CombineExpertOutputs;
use mist_cuda_routed_experts_kernels::expert_routing::ExpertRouting;
use mist_cuda_routed_experts_kernels::expert_tiles::ExpertTiles;
use mist_cuda_routed_experts_kernels::group_expert_assignments::GroupExpertAssignments;
use mist_cuda_routed_experts_kernels::nvfp4_expert_input_rows::Nvfp4ExpertInputRows;
use mist_cuda_routed_experts_kernels::nvfp4_expert_linear_rows::Nvfp4ExpertLinearRows;
use mist_cuda_routed_experts_kernels::nvfp4_expert_weights::Nvfp4ExpertWeights;
use mist_cuda_routed_experts_kernels::routed_experts_launch::RoutedExpertsLaunch;
use mist_cuda_routed_experts_kernels::swiglu_and_quantize_nvfp4_grouped_rows::SwigluAndQuantizeNvfp4GroupedRows;
use mist_cuda_swiglu_kernels::swiglu_launch::SwigluLaunch;
use mist_cuda_swiglu_kernels::swiglu_rows::SwigluRows;
use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;

use crate::attention_layer_weights::AttentionLayerWeights;
use crate::decoder_layer_weights::DecoderLayerWeights;
use crate::gdn_layer_fragment_offsets::GdnLayerFragmentOffsets;
use crate::gdn_layer_weights::GdnLayerWeights;
use crate::hyper_connection_mix_weights::HyperConnectionMixWeights;
use crate::hyper_connection_weights::HyperConnectionWeights;
use crate::moe_layer_weights::MoeLayerWeights;
use crate::ple_layer_weights::PleLayerWeights;
use crate::prepared_round::PreparedRound;
use crate::qsa_layer_kv_pages::QsaLayerKvPages;
use crate::qsa_layer_weights::QsaLayerWeights;
use crate::qwen4_backend_capacity::Qwen4BackendCapacity;
use crate::qwen4_cuda_backend_error::Qwen4CudaBackendError;
use crate::qwen4_device_pools::Qwen4DevicePools;
use crate::qwen4_device_weights::Qwen4DeviceWeights;
use crate::qwen4_model_dimensions::Qwen4ModelDimensions;
use crate::round_readout_kind::RoundReadoutKind;
use crate::routed_expert_weights::RoutedExpertWeights;

struct GdnLayerLaunchParts {
    frags: GdnLayerFragmentOffsets,
    qkv_width: NonZeroU32,
    active_slots: NonZeroU32,
    sequences: SlottedSequences,
    delta_rule_states: DeltaRuleStates,
    chunk_coefficients: DeltaRuleChunkCoefficients,
}

#[derive(Clone, Copy)]
struct Nvfp4RoutedArgs {
    gate_up_packed: CudaDeviceRegion,
    gate_up_block_scales: CudaDeviceRegion,
    gate_up_shared_input_global_scale: CudaDeviceRegion,
    gate_up_accumulator_scales: CudaDeviceRegion,
    down_packed: CudaDeviceRegion,
    down_block_scales: CudaDeviceRegion,
    down_input_global_scales: CudaDeviceRegion,
    down_accumulator_scales: CudaDeviceRegion,
}

pub struct ForwardContext<'ctx> {
    pub kernels: &'ctx KernelFamilies,
    pub stream: &'ctx CudaStream,
    pub ple_fp8_weight_scale: Option<f32>,
    pub dimensions: &'ctx Qwen4ModelDimensions,
    pub capacity: &'ctx Qwen4BackendCapacity,
    pub weights: &'ctx Qwen4DeviceWeights,
    pub pools: &'ctx Qwen4DevicePools,
    pub vocabulary_token_bits: CudaDeviceRegion,
    pub round: &'ctx PreparedRound,
}

impl ForwardContext<'_> {
    /// Enqueues the PLE layer, all subsequent decoder layers, and the requested final readout.
    pub fn enqueue_post_ple(&self) -> Result<(), Qwen4CudaBackendError> {
        let ple_split = self.dimensions.ple_layer_index as usize;
        self.weights
            .layers
            .iter()
            .skip(ple_split)
            .try_for_each(|layer| self.enqueue_decoder_layer(layer))
            .and_then(|()| self.enqueue_final_readout())
    }

    /// Enqueues embedding lookup, hyper-stream expansion, and all layers before the PLE layer.
    pub fn enqueue_pre_ple(&self) -> Result<(), Qwen4CudaBackendError> {
        let device = self.kernels.device();
        let ws = &self.pools.workspace;
        let dims = self.dimensions;
        let tokens = self.round.token_count;
        let ple_split = dims.ple_layer_index as usize;

        self.kernels
            .embedding_lookup()
            .enqueue_on_stream(
                device,
                self.stream,
                &EmbeddingLookupLaunch::GatherEmbeddingRows(GatherEmbeddingRows {
                    embedding_rows: self.weights.embed_tokens,
                    embedding_row_count: dims.vocabulary_size,
                    column_count: dims.hidden_size,
                    token_ids: ws.metadata.token_ids,
                    token_count: tokens,
                    gathered_rows: ws.embedded_rows,
                }),
            )
            .map_err(Qwen4CudaBackendError::EmbeddingLookupKernel)
            .and_then(|()| {
                self.kernels
                    .qwen4_hyper_connection()
                    .launch_on_stream(
                        device,
                        self.stream,
                        &Qwen4HyperConnectionLaunch::ExpandHyperStreams(ExpandHyperStreams {
                            input_rows: ws.embedded_rows,
                            token_count: tokens,
                            hidden_size: dims.hidden_size,
                            stream_count: dims.hyper_connection_stream_count,
                            output_rows: ws.hyper_states,
                        }),
                        DependentLaunch::for_round_token_count(self.round.token_count),
                    )
                    .map_err(Qwen4CudaBackendError::HyperConnectionKernel)
            })
            .and_then(|()| {
                self.weights
                    .layers
                    .iter()
                    .take(ple_split)
                    .try_for_each(|layer| self.enqueue_decoder_layer(layer))
            })
    }

    fn build_gdn_derive_inputs(
        &self,
        &GdnLayerWeights {
            conv1d_f32,
            decay_rates_f64,
            dt_biases_f64,
            ..
        }: &GdnLayerWeights,
        &GdnLayerLaunchParts {
            frags,
            qkv_width,
            active_slots,
            sequences,
            delta_rule_states,
            chunk_coefficients,
        }: &GdnLayerLaunchParts,
    ) -> DeriveDeltaRuleInputs {
        let ws = &self.pools.workspace;
        let dims = self.dimensions;
        let tokens = self.round.token_count;

        DeriveDeltaRuleInputs {
            convolution_and_token_gates: ConvolveChannelsAndDeriveTokenGates {
                convolution: CausalConvolveChannels {
                    inputs: ws.gdn_qkv,
                    channel_kernels: conv1d_f32,
                    token_count: tokens,
                    sequences,
                    token_chunks: SegmentChunks {
                        chunks: ws.metadata.conv_token_chunks,
                        chunk_count: self.round.conv_chunk_count,
                    },
                    states: ConvolutionStates {
                        fragments: RecurrentStateFragments {
                            addresses: self.pools.gdn_fragment_addresses,
                            sequence_slot_count: active_slots,
                            fragments_per_sequence_slot: self.pools.gdn_fragments_per_slot,
                            first_fragment: frags.conv,
                        },
                        channel_count: qkv_width,
                        kernel_size: dims.linear_attention_conv_kernel_size,
                    },
                    mid_segment_snapshot_saves: ws.empty_mid_segment_saves,
                    outputs: ws.gdn_convolved,
                },
                token_gates: DeriveDeltaRuleTokenGates {
                    gate_inputs: DeltaRuleTokenGateInputs {
                        decay_inputs: TokenRowColumns {
                            rows: ws.gdn_a,
                            row_column_count: dims.linear_attention_value_head_count,
                            first_column: 0,
                        },
                        beta_inputs: TokenRowColumns {
                            rows: ws.gdn_b,
                            row_column_count: dims.linear_attention_value_head_count,
                            first_column: 0,
                        },
                    },
                    decay_parameters: DeltaRuleDecayParameters {
                        decay_rates: decay_rates_f64,
                        dt_biases: dt_biases_f64,
                    },
                    token_count: tokens,
                    value_head_count: dims.linear_attention_value_head_count,
                    token_gates: ws.gdn_token_gates,
                },
            },
            head_normalization_and_chunk_coefficients:
                NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients {
                    query_columns: TokenRowColumns {
                        rows: ws.gdn_convolved,
                        row_column_count: qkv_width,
                        first_column: 0,
                    },
                    first_key_column: dims.gdn_key_width(),
                    token_gates: ws.gdn_token_gates,
                    token_positions: ws.metadata.token_positions,
                    token_count: tokens,
                    sequences,
                    chunks: SegmentChunks {
                        chunks: ws.metadata.delta_rule_chunks,
                        chunk_count: self.round.delta_rule_chunk_count,
                    },
                    states: delta_rule_states,
                    normalization: DeltaRuleHeadNormalization {
                        epsilon: f64::from(dims.rms_norm_epsilon),
                        query_scale: 1.0
                            / f64::from(dims.linear_attention_key_head_dim.get()).sqrt(),
                    },
                    normalized_queries: ws.gdn_norm_q,
                    normalized_keys: ws.gdn_norm_k,
                    chunk_coefficients,
                },
        }
    }

    fn build_gdn_launch_parts(
        &self,
        gdn_layer_index: usize,
        qkv_width: NonZeroU32,
    ) -> Result<GdnLayerLaunchParts, Qwen4CudaBackendError> {
        let ws = &self.pools.workspace;
        let dims = self.dimensions;
        let active_slots = self.pools.total_active_slots;
        self.pools
            .gdn_layer_fragments
            .get(gdn_layer_index)
            .copied()
            .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
            .map(|frags| GdnLayerLaunchParts {
                frags,
                qkv_width,
                active_slots,
                sequences: SlottedSequences {
                    token_starts: ws.metadata.sequence_token_starts,
                    token_counts: ws.metadata.sequence_token_counts,
                    sequence_slots: ws.metadata.sequence_slots,
                    sequence_count: self.round.sequence_count,
                },
                delta_rule_states: DeltaRuleStates {
                    fragments: RecurrentStateFragments {
                        addresses: self.pools.gdn_fragment_addresses,
                        sequence_slot_count: active_slots,
                        fragments_per_sequence_slot: self.pools.gdn_fragments_per_slot,
                        first_fragment: frags.first_value_head,
                    },
                    first_open_chunk_rows_fragment: frags.first_open_chunk_rows,
                    first_open_chunk_keys_fragment: frags.first_open_chunk_keys,
                    value_head_count: dims.linear_attention_value_head_count,
                    query_key_head_count: dims.linear_attention_key_head_count,
                    key_dimension: dims.linear_attention_key_head_dim,
                    value_dimension: dims.linear_attention_value_head_dim,
                },
                chunk_coefficients: DeltaRuleChunkCoefficients {
                    residual_weights: ws.gdn_residual_weights,
                    query_coefficients: ws.gdn_query_coefficients,
                    decays_to_chunk_end: ws.gdn_decays_to_chunk_end,
                    decays_since_chunk_start: ws.gdn_decays_since_chunk_start,
                },
            })
    }

    fn enqueue_decoder_layer(
        &self,
        DecoderLayerWeights {
            attn_hc,
            attention,
            mlp_hc,
            moe,
            ple,
        }: &DecoderLayerWeights,
    ) -> Result<(), Qwen4CudaBackendError> {
        let ws = &self.pools.workspace;
        let ple_res = ple.map_or(Ok(()), |ple_weights| self.enqueue_ple_layer(&ple_weights));
        ple_res
            .and_then(|()| self.enqueue_hc_mix(&attn_hc.mix, ws.block_input))
            .and_then(|()| match *attention {
                AttentionLayerWeights::Gdn {
                    gdn_layer_index,
                    weights,
                } => self.enqueue_gdn_layer(gdn_layer_index, &weights),
                AttentionLayerWeights::Qsa {
                    qsa_layer_index,
                    weights,
                } => self.enqueue_qsa_layer(qsa_layer_index, &weights),
            })
            .and_then(|()| self.enqueue_hc_inject(attn_hc))
            .and_then(|()| self.enqueue_hc_mix(&mlp_hc.mix, ws.block_input))
            .and_then(|()| self.enqueue_moe_layer(moe))
            .and_then(|()| self.enqueue_hc_inject(mlp_hc))
    }

    fn enqueue_final_readout(&self) -> Result<(), Qwen4CudaBackendError> {
        if self.round.readout_kind == RoundReadoutKind::None {
            return Ok(());
        }

        let device = self.kernels.device();
        let ws = &self.pools.workspace;
        let dims = self.dimensions;
        u32::try_from(self.round.readout_row_indices.len())
            .ok()
            .and_then(NonZeroU32::new)
            .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
            .and_then(|readout_count| {
                self.enqueue_hc_mix(&self.weights.final_hc_mixer, ws.block_input)
                    .and_then(|()| {
                        let is_identity_readout = readout_count == self.round.token_count
                            && self
                                .round
                                .readout_row_indices
                                .iter()
                                .enumerate()
                                .all(|(idx, &row)| row as usize == idx);

                        if is_identity_readout {
                            Ok(ws.block_input)
                        } else {
                            self.kernels
                                .embedding_lookup()
                                .enqueue_on_stream(
                                    device,
                                    self.stream,
                                    &EmbeddingLookupLaunch::GatherEmbeddingRows(
                                        GatherEmbeddingRows {
                                            embedding_rows: ws.block_input,
                                            embedding_row_count: self.round.token_count,
                                            column_count: dims.hidden_size,
                                            token_ids: ws.metadata.readout_row_indices,
                                            token_count: readout_count,
                                            gathered_rows: ws.readout_hidden,
                                        },
                                    ),
                                )
                                .map_err(Qwen4CudaBackendError::EmbeddingLookupKernel)
                                .map(|()| ws.readout_hidden)
                        }
                    })
                    .and_then(|lm_head_input| {
                        self.kernels
                            .dense_projection()
                            .enqueue_vocabulary_logit_projection_on_stream(
                                device,
                                self.stream,
                                &VocabularyLogitProjection {
                                    rows: LinearRows {
                                        input_rows: lm_head_input,
                                        weight: self.weights.lm_head,
                                        row_count: readout_count,
                                        input_column_count: dims.hidden_size,
                                        output_column_count: dims.vocabulary_size,
                                        output_rows: ws.logits_f32,
                                    },
                                },
                            )
                            .map_err(Qwen4CudaBackendError::DenseProjectionKernel)
                    })
                    .and_then(|()| match self.round.readout_kind {
                        RoundReadoutKind::HighestLogit => self
                            .kernels
                            .logit_argmax()
                            .enqueue_on_stream(
                                device,
                                self.stream,
                                HighestVocabularyLogitRows {
                                    logit_rows: ws.logits_f32,
                                    vocabulary_token_bits: self.vocabulary_token_bits,
                                    row_count: readout_count,
                                    logit_row_width: dims.vocabulary_size,
                                    highest_logits: ws.highest_logits,
                                },
                            )
                            .map_err(Qwen4CudaBackendError::LogitArgmaxKernel),
                        RoundReadoutKind::GpuSampled => self
                            .kernels
                            .logit_sampling()
                            .enqueue_on_stream(
                                device,
                                self.stream,
                                SampleLogitRows {
                                    logit_rows: ws.logits_f32,
                                    vocabulary_token_bits: self.vocabulary_token_bits,
                                    row_allowed_bitmasks: ws.sampling_row_allowed_bitmasks,
                                    row_disallowed_token_ids: ws.sampling_row_disallowed_token_ids,
                                    row_configs: ws.sampling_row_configs,
                                    row_count: readout_count,
                                    logit_row_width: dims.vocabulary_size,
                                    sampled_records: ws.sampled_logit_records,
                                },
                            )
                            .map_err(Qwen4CudaBackendError::LogitSamplingKernel),
                        RoundReadoutKind::FullLogits | RoundReadoutKind::None => Ok(()),
                    })
            })
    }

    fn enqueue_gdn_layer(
        &self,
        gdn_layer_index: usize,
        gdn: &GdnLayerWeights,
    ) -> Result<(), Qwen4CudaBackendError> {
        let device = self.kernels.device();
        let ws = &self.pools.workspace;
        let dims = self.dimensions;
        let tokens = self.round.token_count;

        NonZeroU32::new(dims.gdn_qkv_width())
            .zip(NonZeroU32::new(dims.gdn_value_width()))
            .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
            .and_then(|(qkv_width, value_width)| {
                self.enqueue_gdn_projections(gdn, qkv_width, value_width)
                    .and_then(|()| self.build_gdn_launch_parts(gdn_layer_index, qkv_width))
                    .and_then(|parts| {
                        let derive_inputs = self.build_gdn_derive_inputs(gdn, &parts);
                        self.kernels
                            .gated_delta_rule()
                            .enqueue_delta_rule_inputs_on_stream(
                                device,
                                self.stream,
                                &derive_inputs,
                            )
                            .map_err(Qwen4CudaBackendError::GatedDeltaRuleKernel)
                            .and_then(|()| {
                                self.kernels
                                    .gated_delta_rule()
                                    .enqueue_on_stream(
                                        device,
                                        self.stream,
                                        &GatedDeltaRuleLaunch::GatedDeltaRuleHeads(
                                            GatedDeltaRuleHeads {
                                                token_inputs: DeltaRuleTokenInputs {
                                                    queries: ws.gdn_norm_q,
                                                    keys: ws.gdn_norm_k,
                                                    values: TokenRowColumns {
                                                        rows: ws.gdn_convolved,
                                                        row_column_count: qkv_width,
                                                        first_column: dims
                                                            .gdn_key_width()
                                                            .saturating_mul(2),
                                                    },
                                                    token_gates: ws.gdn_token_gates,
                                                    token_positions: ws.metadata.token_positions,
                                                    token_count: tokens,
                                                },
                                                chunk_coefficients: parts.chunk_coefficients,
                                                sequences: parts.sequences,
                                                states: parts.delta_rule_states,
                                                mid_segment_snapshot_saves: ws
                                                    .empty_mid_segment_saves,
                                                outputs: ws.gdn_heads_out,
                                            },
                                        ),
                                    )
                                    .map_err(Qwen4CudaBackendError::GatedDeltaRuleKernel)
                            })
                    })
                    .and_then(|()| {
                        self.kernels
                            .normalization()
                            .enqueue_on_stream(
                                device,
                                self.stream,
                                &NormalizationLaunch::GatedRmsNorm(GatedRmsNormRows {
                                    input_rows: ws.gdn_heads_out,
                                    gate_rows: ws.gdn_z,
                                    scale: gdn.norm_f32,
                                    epsilon: f64::from(dims.rms_norm_epsilon),
                                    token_count: tokens,
                                    heads_per_token: dims.linear_attention_value_head_count,
                                    column_count: dims.linear_attention_value_head_dim,
                                    output_rows: ws.gdn_gated_out,
                                }),
                                DependentLaunch::for_round_token_count(self.round.token_count),
                            )
                            .map_err(Qwen4CudaBackendError::NormalizationKernel)
                    })
                    .and_then(|()| {
                        self.enqueue_linear(
                            ws.gdn_gated_out,
                            gdn.out_proj,
                            tokens,
                            value_width,
                            dims.hidden_size,
                            ws.block_output,
                        )
                    })
            })
    }

    fn enqueue_gdn_projections(
        &self,
        &GdnLayerWeights {
            in_proj_qkv_gate_decay_beta,
            ..
        }: &GdnLayerWeights,
        qkv_width: NonZeroU32,
        value_width: NonZeroU32,
    ) -> Result<(), Qwen4CudaBackendError> {
        let ws = &self.pools.workspace;
        let dims = self.dimensions;
        let tokens = self.round.token_count;

        self.enqueue_split_linear(
            ws.block_input,
            in_proj_qkv_gate_decay_beta,
            tokens,
            dims.hidden_size,
            ProjectionOutputSegments::Four([
                ProjectionOutputSegment {
                    output_column_count: qkv_width,
                    output_rows: ws.gdn_qkv,
                },
                ProjectionOutputSegment {
                    output_column_count: value_width,
                    output_rows: ws.gdn_z,
                },
                ProjectionOutputSegment {
                    output_column_count: dims.linear_attention_value_head_count,
                    output_rows: ws.gdn_a,
                },
                ProjectionOutputSegment {
                    output_column_count: dims.linear_attention_value_head_count,
                    output_rows: ws.gdn_b,
                },
            ]),
        )
    }

    fn enqueue_grouped_rms_norm(
        &self,
        input_rows: CudaDeviceRegion,
        weight: CudaDeviceRegion,
        output_rows: CudaDeviceRegion,
    ) -> Result<(), Qwen4CudaBackendError> {
        let dims = self.dimensions;
        self.kernels
            .qwen4_hyper_connection()
            .launch_on_stream(
                self.kernels.device(),
                self.stream,
                &Qwen4HyperConnectionLaunch::GroupedZeroCenteredRmsNormRows(
                    GroupedZeroCenteredRmsNormRows {
                        input_rows,
                        unit_offset_weight: weight,
                        epsilon: f64::from(dims.rms_norm_epsilon),
                        token_count: self.round.token_count,
                        group_count: dims.hyper_connection_stream_count,
                        group_size: dims.hidden_size,
                        output_rows,
                    },
                ),
                DependentLaunch::for_round_token_count(self.round.token_count),
            )
            .map_err(Qwen4CudaBackendError::HyperConnectionKernel)
    }

    fn enqueue_hc_inject(
        &self,
        &HyperConnectionWeights { block_inject, .. }: &HyperConnectionWeights,
    ) -> Result<(), Qwen4CudaBackendError> {
        let ws = &self.pools.workspace;
        let dims = self.dimensions;
        let tokens = self.round.token_count;

        self.kernels
            .qwen4_hyper_connection()
            .launch_on_stream(
                self.kernels.device(),
                self.stream,
                &Qwen4HyperConnectionLaunch::HyperStreamInject(HyperStreamInject {
                    input_streams: ws.hyper_states,
                    normed_streams: ws.hyper_normed,
                    block_inject_weight: block_inject,
                    block_output: ws.block_output,
                    token_count: tokens,
                    stream_count: dims.hyper_connection_stream_count,
                    hidden_size: dims.hidden_size,
                    output_streams: ws.hyper_states,
                }),
                DependentLaunch::for_round_token_count(self.round.token_count),
            )
            .map_err(Qwen4CudaBackendError::HyperConnectionKernel)
    }

    fn enqueue_hc_mix(
        &self,
        &HyperConnectionMixWeights {
            hc_norm,
            input_mix_down,
            input_mix_up,
        }: &HyperConnectionMixWeights,
        output_rows: CudaDeviceRegion,
    ) -> Result<(), Qwen4CudaBackendError> {
        let ws = &self.pools.workspace;
        let dims = self.dimensions;

        NonZeroU32::new(dims.hyper_width())
            .zip(u16::try_from(dims.hyper_connection_stream_count.get()).ok())
            .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
            .and_then(|(hc_width, stream_count_u16)| {
                let reciprocal_streams = 1.0_f32 / f32::from(stream_count_u16);
                let dependent_launch =
                    DependentLaunch::for_round_token_count(self.round.token_count);

                self.enqueue_grouped_rms_norm(ws.hyper_states, hc_norm, ws.hyper_normed)
                    .and_then(|()| {
                        self.enqueue_hc_mix_tensor_core(
                            input_mix_down,
                            input_mix_up,
                            output_rows,
                            hc_width,
                            reciprocal_streams,
                            dependent_launch,
                        )
                    })
            })
    }

    fn enqueue_hc_mix_tensor_core(
        &self,
        input_mix_down: CudaDeviceRegion,
        input_mix_up: CudaDeviceRegion,
        output_rows: CudaDeviceRegion,
        hc_width: NonZeroU32,
        reciprocal_streams: f32,
        dependent_launch: DependentLaunch,
    ) -> Result<(), Qwen4CudaBackendError> {
        let device = self.kernels.device();
        let ws = &self.pools.workspace;
        let dims = self.dimensions;
        let tokens = self.round.token_count;

        self.enqueue_linear(
            ws.hyper_normed,
            input_mix_down,
            tokens,
            hc_width,
            dims.hyper_connection_low_rank,
            ws.hc_silu,
        )
        .and_then(|()| {
            self.kernels
                .qwen4_hyper_connection()
                .launch_on_stream(
                    device,
                    self.stream,
                    &Qwen4HyperConnectionLaunch::ScaleSiluRows(ScaleSiluRows {
                        input_rows: ws.hc_silu,
                        pre_silu_scale: reciprocal_streams,
                        column_count: dims.hyper_connection_low_rank,
                        token_count: tokens,
                        output_rows: ws.hc_silu,
                    }),
                    dependent_launch,
                )
                .map_err(Qwen4CudaBackendError::HyperConnectionKernel)
        })
        .and_then(|()| {
            self.enqueue_linear(
                ws.hc_silu,
                input_mix_up,
                tokens,
                dims.hyper_connection_low_rank,
                hc_width,
                ws.hc_up,
            )
        })
        .and_then(|()| {
            self.kernels
                .qwen4_hyper_connection()
                .launch_on_stream(
                    device,
                    self.stream,
                    &Qwen4HyperConnectionLaunch::HyperStreamMixFromLogits(
                        HyperStreamMixFromLogits {
                            mix_logits: ws.hc_up,
                            normed_streams: ws.hyper_normed,
                            stream_count: dims.hyper_connection_stream_count,
                            hidden_size: dims.hidden_size,
                            token_count: tokens,
                            mixed_output: output_rows,
                        },
                    ),
                    dependent_launch,
                )
                .map_err(Qwen4CudaBackendError::HyperConnectionKernel)
        })
    }

    fn enqueue_linear(
        &self,
        input_rows: CudaDeviceRegion,
        weight: CudaDeviceRegion,
        row_count: NonZeroU32,
        input_column_count: NonZeroU32,
        output_column_count: NonZeroU32,
        output_rows: CudaDeviceRegion,
    ) -> Result<(), Qwen4CudaBackendError> {
        self.kernels
            .dense_projection()
            .enqueue_on_stream(
                self.kernels.device(),
                self.stream,
                &DenseProjectionLaunch::LinearRows(LinearRows {
                    input_rows,
                    weight,
                    row_count,
                    input_column_count,
                    output_column_count,
                    output_rows,
                }),
            )
            .map_err(Qwen4CudaBackendError::DenseProjectionKernel)
    }

    fn enqueue_moe_layer(&self, moe: &MoeLayerWeights) -> Result<(), Qwen4CudaBackendError> {
        let device = self.kernels.device();
        let ws = &self.pools.workspace;
        let dims = self.dimensions;
        let tokens = self.round.token_count;
        let routing = ExpertRouting {
            expert_count: dims.routed_expert_count,
            experts_per_token: dims.active_expert_count,
        };
        let expert_tiles = ExpertTiles {
            experts: ws.moe_tile_experts,
            first_rows: ws.moe_tile_first_rows,
            row_counts: ws.moe_tile_row_counts,
            count: ws.moe_tile_count,
        };

        tokens
            .checked_mul(dims.active_expert_count)
            .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
            .and_then(|assignment_count| {
                self.enqueue_moe_routing_and_grouping(moe, routing, expert_tiles)
                    .and_then(|()| match moe.routed {
                        RoutedExpertWeights::Nvfp4 {
                            gate_up_packed,
                            gate_up_block_scales,
                            gate_up_shared_input_global_scale,
                            gate_up_accumulator_scales,
                            down_packed,
                            down_block_scales,
                            down_input_global_scales,
                            down_accumulator_scales,
                        } => self.enqueue_routed_nvfp4(
                            routing,
                            expert_tiles,
                            assignment_count,
                            &Nvfp4RoutedArgs {
                                gate_up_packed,
                                gate_up_block_scales,
                                gate_up_shared_input_global_scale,
                                gate_up_accumulator_scales,
                                down_packed,
                                down_block_scales,
                                down_input_global_scales,
                                down_accumulator_scales,
                            },
                        ),
                        RoutedExpertWeights::Bf16 {
                            gate_up_proj,
                            down_proj,
                        } => self.enqueue_routed_bf16(
                            routing,
                            expert_tiles,
                            assignment_count,
                            gate_up_proj,
                            down_proj,
                        ),
                    })
                    .and_then(|()| {
                        self.kernels
                            .routed_experts()
                            .enqueue_on_stream(
                                device,
                                self.stream,
                                &RoutedExpertsLaunch::CombineExpertOutputs(CombineExpertOutputs {
                                    token_expert_routing_weights: ws.moe_routing_weights,
                                    assignment_grouped_row_indices: ws
                                        .moe_assignment_grouped_row_indices,
                                    expert_output_rows: ws.moe_routed_down,
                                    experts_per_token: dims.active_expert_count,
                                    column_count: dims.hidden_size,
                                    token_count: tokens,
                                    output_rows: ws.moe_routed_combined,
                                }),
                            )
                            .map_err(Qwen4CudaBackendError::RoutedExpertsKernel)
                    })
                    .and_then(|()| self.enqueue_shared_expert_and_add(moe))
            })
    }

    fn enqueue_moe_routing_and_grouping(
        &self,
        &MoeLayerWeights {
            router_gate,
            shared_expert_gate,
            ..
        }: &MoeLayerWeights,
        routing: ExpertRouting,
        expert_tiles: ExpertTiles,
    ) -> Result<(), Qwen4CudaBackendError> {
        let device = self.kernels.device();
        let ws = &self.pools.workspace;
        let dims = self.dimensions;
        let tokens = self.round.token_count;

        self.kernels
            .dense_projection()
            .enqueue_on_stream(
                device,
                self.stream,
                &DenseProjectionLaunch::RouterLogitRows(LinearRows {
                    input_rows: ws.block_input,
                    weight: router_gate,
                    row_count: tokens,
                    input_column_count: dims.hidden_size,
                    output_column_count: dims.routed_expert_count,
                    output_rows: ws.moe_router_logits,
                }),
            )
            .map_err(Qwen4CudaBackendError::DenseProjectionKernel)
            .and_then(|()| {
                self.kernels
                    .qwen4_moe()
                    .launch_on_stream(
                        device,
                        self.stream,
                        &Qwen4MoeLaunch::RouteTokensWithSharedGate(RouteTokensWithSharedGate {
                            router_logits: ws.moe_router_logits,
                            token_input_rows: ws.block_input,
                            shared_expert_gate_weight: shared_expert_gate,
                            hidden_size: dims.hidden_size,
                            expert_count: dims.routed_expert_count,
                            experts_per_token: dims.active_expert_count,
                            token_count: tokens,
                            token_experts: ws.moe_token_experts,
                            token_expert_routing_weights: ws.moe_routing_weights,
                            shared_expert_gate_scales: ws.moe_shared_gate_scales,
                        }),
                        DependentLaunch::for_round_token_count(self.round.token_count),
                    )
                    .map_err(Qwen4CudaBackendError::MoeKernel)
            })
            .and_then(|()| {
                self.kernels
                    .routed_experts()
                    .enqueue_on_stream(
                        device,
                        self.stream,
                        &RoutedExpertsLaunch::GroupExpertAssignments(GroupExpertAssignments {
                            token_experts: ws.moe_token_experts,
                            routing,
                            token_count: tokens,
                            grouped_row_token_indices: ws.moe_grouped_row_token_indices,
                            assignment_grouped_row_indices: ws.moe_assignment_grouped_row_indices,
                            expert_tiles,
                        }),
                    )
                    .map_err(Qwen4CudaBackendError::RoutedExpertsKernel)
            })
    }

    fn enqueue_ple_conv_and_gate(
        &self,
        conv1d: CudaDeviceRegion,
        norm_conv: CudaDeviceRegion,
        hc_width: NonZeroU32,
        total_slots: NonZeroU32,
    ) -> Result<(), Qwen4CudaBackendError> {
        let device = self.kernels.device();
        let ws = &self.pools.workspace;
        let dims = self.dimensions;
        let tokens = self.round.token_count;

        self.kernels
            .qwen4_ple()
            .launch_on_stream(
                device,
                self.stream,
                &Qwen4PleLaunch::SignedSqrtGate(SignedSqrtGate {
                    normed_keys: ws.ple_keys_normed,
                    normed_queries: ws.ple_queries_normed,
                    value_rows: ws.ple_values,
                    token_count: tokens,
                    stream_count: dims.hyper_connection_stream_count,
                    hidden_size: dims.hidden_size,
                    gated_value_output: ws.ple_gated_values,
                }),
                DependentLaunch::for_round_token_count(self.round.token_count),
            )
            .map_err(Qwen4CudaBackendError::PleKernel)
            .and_then(|()| {
                self.enqueue_grouped_rms_norm(ws.ple_gated_values, norm_conv, ws.ple_conv_input)
            })
            .and_then(|()| {
                self.kernels
                    .qwen4_ple()
                    .launch_on_stream(
                        device,
                        self.stream,
                        &Qwen4PleLaunch::DilatedConv1dSiluAdd(DilatedConv1dSiluAdd {
                            conv_input: ws.ple_conv_input,
                            gated_value: ws.ple_gated_values,
                            conv_weight: conv1d,
                            conv_states: self.pools.ple_conv_states,
                            sequence_slots: ws.metadata.sequence_slots,
                            sequence_token_starts: ws.metadata.sequence_token_starts,
                            sequence_token_counts: ws.metadata.sequence_token_counts,
                            channel_count: hc_width,
                            kernel_size: dims.ple_conv_kernel_size,
                            dilation: dims.ple_conv_dilation,
                            slot_count: total_slots,
                            sequence_count: self.round.sequence_count,
                            total_token_count: tokens,
                            residual_hidden_states: ws.hyper_states,
                        }),
                        DependentLaunch::for_round_token_count(self.round.token_count),
                    )
                    .map_err(Qwen4CudaBackendError::PleKernel)
            })
    }

    fn enqueue_ple_layer(
        &self,
        &PleLayerWeights {
            conv1d,
            key_value_proj,
            norm_conv,
            norm_key,
            norm_query,
        }: &PleLayerWeights,
    ) -> Result<(), Qwen4CudaBackendError> {
        let device = self.kernels.device();
        let ws = &self.pools.workspace;
        let dims = self.dimensions;
        let tokens = self.round.token_count;

        let total_slots = self.pools.total_recurrent_slots;
        NonZeroU32::new(dims.hyper_width())
            .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
            .and_then(|hc_width| {
                self.ple_fp8_weight_scale
                    .map_or(Ok(()), |weight_scale| {
                        self.kernels
                            .qwen4_ple()
                            .launch_on_stream(
                                device,
                                self.stream,
                                &Qwen4PleLaunch::DequantizeFp8NgramRows(DequantizeFp8NgramRows {
                                    fp8_bytes: ws.ple_fp8_staging,
                                    weight_scale,
                                    token_count: tokens,
                                    embedding_dim: dims.ple_embedding_dim,
                                    output_rows: ws.ple_embeddings,
                                }),
                                DependentLaunch::for_round_token_count(self.round.token_count),
                            )
                            .map_err(Qwen4CudaBackendError::PleKernel)
                    })
                    .and_then(|()| {
                        self.enqueue_split_linear(
                            ws.ple_embeddings,
                            key_value_proj,
                            tokens,
                            dims.ple_embedding_dim,
                            ProjectionOutputSegments::Two([
                                ProjectionOutputSegment {
                                    output_column_count: hc_width,
                                    output_rows: ws.ple_keys,
                                },
                                ProjectionOutputSegment {
                                    output_column_count: dims.hidden_size,
                                    output_rows: ws.ple_values,
                                },
                            ]),
                        )
                    })
                    .and_then(|()| {
                        self.enqueue_grouped_rms_norm(ws.ple_keys, norm_key, ws.ple_keys_normed)
                    })
                    .and_then(|()| {
                        self.enqueue_grouped_rms_norm(
                            ws.hyper_states,
                            norm_query,
                            ws.ple_queries_normed,
                        )
                    })
                    .and_then(|()| {
                        self.enqueue_ple_conv_and_gate(conv1d, norm_conv, hc_width, total_slots)
                    })
            })
    }

    fn enqueue_qsa_indexer(
        &self,
        &QsaLayerWeights {
            indexer_q_norm,
            indexer_k_norm,
            ..
        }: &QsaLayerWeights,
        QsaLayerKvPages {
            compressed_keys, ..
        }: QsaLayerKvPages,
        tail_states: CudaDeviceRegion,
        key_blocks_per_page: NonZeroU32,
        total_slots: NonZeroU32,
    ) -> Result<(), Qwen4CudaBackendError> {
        let device = self.kernels.device();
        let ws = &self.pools.workspace;
        let dims = self.dimensions;
        let tokens = self.round.token_count;

        self.kernels
            .qwen4_sparse_attention()
            .launch_on_stream(
                device,
                self.stream,
                &Qwen4SparseAttentionLaunch::PrepareIndexQueries(PrepareIndexQueries {
                    index_qk_rows: ws.qsa_index_qk,
                    query_norm_weight: indexer_q_norm,
                    rotary_inv_freq: self.weights.rotary_inv_freq_f32,
                    token_positions: ws.metadata.token_positions,
                    epsilon: f64::from(dims.rms_norm_epsilon),
                    indexer_query_head_count: dims.indexer_query_head_count,
                    indexer_head_dim: dims.indexer_head_dim,
                    rotary_dim: dims.full_attention_rotary_dim,
                    token_count: tokens,
                    prepared_indexer_queries: ws.qsa_index_q,
                }),
                DependentLaunch::for_round_token_count(self.round.token_count),
            )
            .map_err(Qwen4CudaBackendError::SparseAttentionKernel)
            .and_then(|()| {
                self.kernels
                    .qwen4_sparse_attention()
                    .launch_on_stream(
                        device,
                        self.stream,
                        &Qwen4SparseAttentionLaunch::CompressIndexKeys(CompressIndexKeys {
                            index_qk_rows: ws.qsa_index_qk,
                            key_norm_weight: indexer_k_norm,
                            rotary_inv_freq: self.weights.rotary_inv_freq_f32,
                            epsilon: f64::from(dims.rms_norm_epsilon),
                            compression_tail_states: tail_states,
                            compressed_key_pages: compressed_keys,
                            page_tables: ws.metadata.page_tables,
                            sequence_slots: ws.metadata.sequence_slots,
                            sequence_page_table_offsets: ws.metadata.sequence_page_table_offsets,
                            sequence_token_starts: ws.metadata.sequence_token_starts,
                            sequence_token_counts: ws.metadata.sequence_token_counts,
                            sequence_past_lengths: ws.metadata.sequence_past_lengths,
                            indexer_query_head_count: dims.indexer_query_head_count,
                            indexer_head_dim: dims.indexer_head_dim,
                            rotary_dim: dims.full_attention_rotary_dim,
                            compress_ratio: dims.indexer_compress_ratio,
                            key_blocks_per_page,
                            page_count: self.pools.total_kv_pages,
                            slot_count: total_slots,
                            sequence_count: self.round.sequence_count,
                            total_token_count: tokens,
                        }),
                        DependentLaunch::for_round_token_count(self.round.token_count),
                    )
                    .map_err(Qwen4CudaBackendError::SparseAttentionKernel)
            })
            .and_then(|()| {
                self.kernels
                    .qwen4_sparse_attention()
                    .launch_on_stream(
                        device,
                        self.stream,
                        &Qwen4SparseAttentionLaunch::ScoreAndSelectKeyBlocks(
                            ScoreAndSelectKeyBlocks {
                                prepared_indexer_queries: ws.qsa_index_q,
                                compressed_key_pages: compressed_keys,
                                page_tables: ws.metadata.page_tables,
                                token_page_table_offsets: ws.metadata.token_page_table_offsets,
                                token_positions: ws.metadata.token_positions,
                                indexer_query_head_count: dims.indexer_query_head_count,
                                indexer_head_dim: dims.indexer_head_dim,
                                compress_ratio: dims.indexer_compress_ratio,
                                key_block_budget: dims.indexer_key_block_budget,
                                key_blocks_per_page,
                                page_count: self.pools.total_kv_pages,
                                token_count: tokens,
                                selected_key_block_counts: ws.qsa_selected_counts,
                                selected_key_block_indices: ws.qsa_selected_indices,
                            },
                        ),
                        DependentLaunch::for_round_token_count(self.round.token_count),
                    )
                    .map_err(Qwen4CudaBackendError::SparseAttentionKernel)
            })
    }

    fn enqueue_qsa_layer(
        &self,
        qsa_layer_index: usize,
        qsa: &QsaLayerWeights,
    ) -> Result<(), Qwen4CudaBackendError> {
        let ws = &self.pools.workspace;
        let dims = self.dimensions;
        let cap = self.capacity;
        let tokens = self.round.token_count;

        let total_slots = self.pools.total_recurrent_slots;
        NonZeroU32::new(dims.qsa_query_width())
            .zip(NonZeroU32::new(cap.key_blocks_per_kv_page(dims)))
            .zip(self.pools.kv_layers.get(qsa_layer_index).copied())
            .zip(self.pools.qsa_tail_states.get(qsa_layer_index).copied())
            .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
            .and_then(
                |(((q_width, key_blocks_per_page), kv_pages), tail_states)| {
                    self.enqueue_qsa_projections(qsa)
                        .and_then(|()| self.enqueue_qsa_prep_qkv(qsa, kv_pages))
                        .and_then(|()| {
                            self.enqueue_qsa_indexer(
                                qsa,
                                kv_pages,
                                tail_states,
                                key_blocks_per_page,
                                total_slots,
                            )
                        })
                        .and_then(|()| self.enqueue_qsa_sparse_attend(kv_pages))
                        .and_then(|()| {
                            self.enqueue_linear(
                                ws.qsa_attn_out,
                                qsa.o_proj,
                                tokens,
                                q_width,
                                dims.hidden_size,
                                ws.block_output,
                            )
                        })
                },
            )
    }

    fn enqueue_qsa_prep_qkv(
        &self,
        &QsaLayerWeights { q_norm, k_norm, .. }: &QsaLayerWeights,
        QsaLayerKvPages { keys, values, .. }: QsaLayerKvPages,
    ) -> Result<(), Qwen4CudaBackendError> {
        let ws = &self.pools.workspace;
        let dims = self.dimensions;
        let cap = self.capacity;

        self.kernels
            .qwen4_sparse_attention()
            .launch_on_stream(
                self.kernels.device(),
                self.stream,
                &Qwen4SparseAttentionLaunch::PrepareQkvAndWriteKvPages(PrepareQkvAndWriteKvPages {
                    query_gate_rows: ws.qsa_q_gate,
                    raw_keys: ws.qsa_k,
                    raw_values: ws.qsa_v,
                    query_norm_weight: q_norm,
                    key_norm_weight: k_norm,
                    rotary_inv_freq: self.weights.rotary_inv_freq_f32,
                    page_tables: ws.metadata.page_tables,
                    token_page_table_offsets: ws.metadata.token_page_table_offsets,
                    token_positions: ws.metadata.token_positions,
                    epsilon: f64::from(dims.rms_norm_epsilon),
                    query_head_count: dims.full_attention_query_head_count,
                    kv_head_count: dims.full_attention_kv_head_count,
                    head_dim: dims.full_attention_head_dim,
                    rotary_dim: dims.full_attention_rotary_dim,
                    tokens_per_page: cap.tokens_per_kv_page,
                    page_count: self.pools.total_kv_pages,
                    token_count: self.round.token_count,
                    prepared_queries: ws.qsa_prepared_q,
                    attention_gate_rows: ws.qsa_gate,
                    key_pages: keys,
                    value_pages: values,
                }),
                DependentLaunch::for_round_token_count(self.round.token_count),
            )
            .map_err(Qwen4CudaBackendError::SparseAttentionKernel)
    }

    fn enqueue_qsa_projections(
        &self,
        &QsaLayerWeights {
            in_proj_qkv_indexer,
            ..
        }: &QsaLayerWeights,
    ) -> Result<(), Qwen4CudaBackendError> {
        let ws = &self.pools.workspace;
        let dims = self.dimensions;
        let tokens = self.round.token_count;

        NonZeroU32::new(dims.qsa_query_width().saturating_mul(2))
            .zip(NonZeroU32::new(dims.qsa_kv_width()))
            .zip(NonZeroU32::new(dims.qsa_indexer_qk_width()))
            .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
            .and_then(|((q_gate_width, kv_width), idx_qk_width)| {
                self.enqueue_split_linear(
                    ws.block_input,
                    in_proj_qkv_indexer,
                    tokens,
                    dims.hidden_size,
                    ProjectionOutputSegments::Four([
                        ProjectionOutputSegment {
                            output_column_count: q_gate_width,
                            output_rows: ws.qsa_q_gate,
                        },
                        ProjectionOutputSegment {
                            output_column_count: kv_width,
                            output_rows: ws.qsa_k,
                        },
                        ProjectionOutputSegment {
                            output_column_count: kv_width,
                            output_rows: ws.qsa_v,
                        },
                        ProjectionOutputSegment {
                            output_column_count: idx_qk_width,
                            output_rows: ws.qsa_index_qk,
                        },
                    ]),
                )
            })
    }

    fn enqueue_qsa_sparse_attend(
        &self,
        QsaLayerKvPages { keys, values, .. }: QsaLayerKvPages,
    ) -> Result<(), Qwen4CudaBackendError> {
        let ws = &self.pools.workspace;
        let dims = self.dimensions;
        let cap = self.capacity;

        self.kernels
            .qwen4_sparse_attention()
            .launch_on_stream(
                self.kernels.device(),
                self.stream,
                &Qwen4SparseAttentionLaunch::SparseAttendAndGate(SparseAttendAndGate {
                    prepared_queries: ws.qsa_prepared_q,
                    attention_gate_rows: ws.qsa_gate,
                    key_pages: keys,
                    value_pages: values,
                    page_tables: ws.metadata.page_tables,
                    token_page_table_offsets: ws.metadata.token_page_table_offsets,
                    token_positions: ws.metadata.token_positions,
                    selected_key_block_counts: ws.qsa_selected_counts,
                    selected_key_block_indices: ws.qsa_selected_indices,
                    split_k_scratch: ws.qsa_split_k_scratch,
                    query_head_count: dims.full_attention_query_head_count,
                    kv_head_count: dims.full_attention_kv_head_count,
                    head_dim: dims.full_attention_head_dim,
                    compress_ratio: dims.indexer_compress_ratio,
                    key_block_budget: dims.indexer_key_block_budget,
                    tokens_per_page: cap.tokens_per_kv_page,
                    page_count: self.pools.total_kv_pages,
                    token_count: self.round.token_count,
                    attention_output: ws.qsa_attn_out,
                }),
                DependentLaunch::for_round_token_count(self.round.token_count),
            )
            .map_err(Qwen4CudaBackendError::SparseAttentionKernel)
    }

    fn enqueue_routed_bf16(
        &self,
        routing: ExpertRouting,
        expert_tiles: ExpertTiles,
        assignment_count: NonZeroU32,
        gate_up_proj: CudaDeviceRegion,
        down_proj: CudaDeviceRegion,
    ) -> Result<(), Qwen4CudaBackendError> {
        let device = self.kernels.device();
        let ws = &self.pools.workspace;
        let dims = self.dimensions;

        NonZeroU32::new(dims.routed_expert_intermediate_size.get().saturating_mul(2))
            .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
            .and_then(|two_inter| {
                self.kernels
                    .qwen4_moe()
                    .launch_on_stream(
                        device,
                        self.stream,
                        &Qwen4MoeLaunch::Bf16ExpertLinearGatheringRows(
                            Bf16ExpertLinearGatheringRows {
                                token_input_rows: ws.block_input,
                                grouped_row_token_indices: ws.moe_grouped_row_token_indices,
                                expert_weights: gate_up_proj,
                                routing,
                                expert_tiles,
                                token_count: self.round.token_count,
                                assignment_count,
                                input_column_count: dims.hidden_size,
                                output_column_count: two_inter,
                                output_rows: ws.moe_routed_gate_up,
                            },
                        ),
                        DependentLaunch::for_round_token_count(self.round.token_count),
                    )
                    .map_err(Qwen4CudaBackendError::MoeKernel)
                    .and_then(|()| {
                        self.kernels
                            .swiglu()
                            .enqueue_on_stream(
                                device,
                                self.stream,
                                &SwigluLaunch::SwigluRows(SwigluRows {
                                    gate: TokenRowColumns {
                                        rows: ws.moe_routed_gate_up,
                                        row_column_count: two_inter,
                                        first_column: 0,
                                    },
                                    up: TokenRowColumns {
                                        rows: ws.moe_routed_gate_up,
                                        row_column_count: two_inter,
                                        first_column: dims.routed_expert_intermediate_size.get(),
                                    },
                                    token_count: assignment_count,
                                    column_count: dims.routed_expert_intermediate_size,
                                    output_rows: ws.moe_routed_swiglu_bf16,
                                }),
                                DependentLaunch::for_round_token_count(self.round.token_count),
                            )
                            .map_err(Qwen4CudaBackendError::SwigluKernel)
                    })
                    .and_then(|()| {
                        self.kernels
                            .qwen4_moe()
                            .launch_on_stream(
                                device,
                                self.stream,
                                &Qwen4MoeLaunch::Bf16ExpertLinearGroupedRows(
                                    Bf16ExpertLinearGroupedRows {
                                        grouped_input_rows: ws.moe_routed_swiglu_bf16,
                                        expert_weights: down_proj,
                                        routing,
                                        expert_tiles,
                                        assignment_count,
                                        input_column_count: dims.routed_expert_intermediate_size,
                                        output_column_count: dims.hidden_size,
                                        output_rows: ws.moe_routed_down,
                                    },
                                ),
                                DependentLaunch::for_round_token_count(self.round.token_count),
                            )
                            .map_err(Qwen4CudaBackendError::MoeKernel)
                    })
            })
    }

    fn enqueue_routed_nvfp4(
        &self,
        routing: ExpertRouting,
        expert_tiles: ExpertTiles,
        assignment_count: NonZeroU32,
        args: &Nvfp4RoutedArgs,
    ) -> Result<(), Qwen4CudaBackendError> {
        let device = self.kernels.device();
        let ws = &self.pools.workspace;
        let dims = self.dimensions;
        let tokens = self.round.token_count;

        Nvfp4RowBytes::of_input_columns(dims.hidden_size)
            .zip(NonZeroU32::new(
                dims.routed_expert_intermediate_size.get().saturating_mul(2),
            ))
            .ok_or(Qwen4CudaBackendError::InvalidConfiguration {
                reason: "hidden_size is not a valid NVFP4 row width",
            })
            .and_then(|(hidden_row_bytes, two_inter)| {
                let quantized_input = Nvfp4ActivationRowsAndBlockScales {
                    packed_code_rows: ws.moe_quantized_input_packed,
                    block_scale_rows: ws.moe_quantized_input_scales,
                };
                self.kernels
                    .activation_quantization()
                    .enqueue_on_stream(
                        device,
                        self.stream,
                        &ActivationQuantizationLaunch::QuantizeNvfp4TokenRows(
                            QuantizeNvfp4TokenRows {
                                input_rows: ws.block_input,
                                input_global_scale: args.gate_up_shared_input_global_scale,
                                token_count: tokens,
                                row_bytes: hidden_row_bytes,
                                quantized_rows: quantized_input,
                            },
                        ),
                        DependentLaunch::for_round_token_count(self.round.token_count),
                    )
                    .map_err(Qwen4CudaBackendError::ActivationQuantizationKernel)
                    .and_then(|()| {
                        self.kernels
                            .routed_experts()
                            .enqueue_on_stream(
                                device,
                                self.stream,
                                &RoutedExpertsLaunch::Nvfp4ExpertLinearRows(
                                    Nvfp4ExpertLinearRows {
                                        input_rows: Nvfp4ExpertInputRows::TokenRows {
                                            token_rows: quantized_input,
                                            token_count: tokens,
                                            grouped_row_token_indices: ws
                                                .moe_grouped_row_token_indices,
                                        },
                                        weights: Nvfp4ExpertWeights {
                                            packed_rows: args.gate_up_packed,
                                            block_scale_rows: args.gate_up_block_scales,
                                            accumulator_scales: args.gate_up_accumulator_scales,
                                            output_columns_per_accumulator_scale: dims
                                                .routed_expert_intermediate_size,
                                        },
                                        routing,
                                        expert_tiles,
                                        assignment_count,
                                        input_row_bytes: hidden_row_bytes,
                                        output_column_count: two_inter,
                                        output_rows: ws.moe_routed_gate_up,
                                    },
                                ),
                            )
                            .map_err(Qwen4CudaBackendError::RoutedExpertsKernel)
                    })
                    .and_then(|()| {
                        self.enqueue_routed_nvfp4_swiglu_and_down(
                            routing,
                            expert_tiles,
                            assignment_count,
                            args,
                        )
                    })
            })
    }

    fn enqueue_routed_nvfp4_swiglu_and_down(
        &self,
        routing: ExpertRouting,
        expert_tiles: ExpertTiles,
        assignment_count: NonZeroU32,
        &Nvfp4RoutedArgs {
            down_packed,
            down_block_scales,
            down_input_global_scales,
            down_accumulator_scales,
            ..
        }: &Nvfp4RoutedArgs,
    ) -> Result<(), Qwen4CudaBackendError> {
        let device = self.kernels.device();
        let ws = &self.pools.workspace;
        let dims = self.dimensions;

        Nvfp4RowBytes::of_input_columns(dims.routed_expert_intermediate_size)
            .zip(NonZeroU32::new(
                dims.routed_expert_intermediate_size.get().saturating_mul(2),
            ))
            .ok_or(Qwen4CudaBackendError::InvalidConfiguration {
                reason: "routed_expert_intermediate_size is not a valid NVFP4 row width",
            })
            .and_then(|(inter_row_bytes, two_inter)| {
                let quantized_swiglu = Nvfp4ActivationRowsAndBlockScales {
                    packed_code_rows: ws.moe_routed_swiglu_packed,
                    block_scale_rows: ws.moe_routed_swiglu_scales,
                };
                self.kernels
                    .routed_experts()
                    .enqueue_on_stream(
                        device,
                        self.stream,
                        &RoutedExpertsLaunch::SwigluAndQuantizeNvfp4GroupedRows(
                            SwigluAndQuantizeNvfp4GroupedRows {
                                gate: TokenRowColumns {
                                    rows: ws.moe_routed_gate_up,
                                    row_column_count: two_inter,
                                    first_column: 0,
                                },
                                up: TokenRowColumns {
                                    rows: ws.moe_routed_gate_up,
                                    row_column_count: two_inter,
                                    first_column: dims.routed_expert_intermediate_size.get(),
                                },
                                row_bytes: inter_row_bytes,
                                expert_down_input_global_scales: down_input_global_scales,
                                routing,
                                expert_tiles,
                                assignment_count,
                                quantized_rows: quantized_swiglu,
                            },
                        ),
                    )
                    .map_err(Qwen4CudaBackendError::RoutedExpertsKernel)
                    .and_then(|()| {
                        self.kernels
                            .routed_experts()
                            .enqueue_on_stream(
                                device,
                                self.stream,
                                &RoutedExpertsLaunch::Nvfp4ExpertLinearRows(
                                    Nvfp4ExpertLinearRows {
                                        input_rows: Nvfp4ExpertInputRows::GroupedRows(
                                            quantized_swiglu,
                                        ),
                                        weights: Nvfp4ExpertWeights {
                                            packed_rows: down_packed,
                                            block_scale_rows: down_block_scales,
                                            accumulator_scales: down_accumulator_scales,
                                            output_columns_per_accumulator_scale: dims.hidden_size,
                                        },
                                        routing,
                                        expert_tiles,
                                        assignment_count,
                                        input_row_bytes: inter_row_bytes,
                                        output_column_count: dims.hidden_size,
                                        output_rows: ws.moe_routed_down,
                                    },
                                ),
                            )
                            .map_err(Qwen4CudaBackendError::RoutedExpertsKernel)
                    })
            })
    }

    fn enqueue_shared_expert_and_add(
        &self,
        &MoeLayerWeights {
            shared_expert_gate_up_proj,
            shared_expert_down_proj,
            ..
        }: &MoeLayerWeights,
    ) -> Result<(), Qwen4CudaBackendError> {
        let device = self.kernels.device();
        let ws = &self.pools.workspace;
        let dims = self.dimensions;
        let tokens = self.round.token_count;

        self.enqueue_split_linear(
            ws.block_input,
            shared_expert_gate_up_proj,
            tokens,
            dims.hidden_size,
            ProjectionOutputSegments::Two([
                ProjectionOutputSegment {
                    output_column_count: dims.shared_expert_intermediate_size,
                    output_rows: ws.moe_shared_gate,
                },
                ProjectionOutputSegment {
                    output_column_count: dims.shared_expert_intermediate_size,
                    output_rows: ws.moe_shared_up,
                },
            ]),
        )
        .and_then(|()| {
            self.kernels
                .swiglu()
                .enqueue_on_stream(
                    device,
                    self.stream,
                    &SwigluLaunch::SwigluRows(SwigluRows {
                        gate: TokenRowColumns {
                            rows: ws.moe_shared_gate,
                            row_column_count: dims.shared_expert_intermediate_size,
                            first_column: 0,
                        },
                        up: TokenRowColumns {
                            rows: ws.moe_shared_up,
                            row_column_count: dims.shared_expert_intermediate_size,
                            first_column: 0,
                        },
                        token_count: tokens,
                        column_count: dims.shared_expert_intermediate_size,
                        output_rows: ws.moe_shared_swiglu,
                    }),
                    DependentLaunch::for_round_token_count(self.round.token_count),
                )
                .map_err(Qwen4CudaBackendError::SwigluKernel)
        })
        .and_then(|()| {
            self.enqueue_linear(
                ws.moe_shared_swiglu,
                shared_expert_down_proj,
                tokens,
                dims.shared_expert_intermediate_size,
                dims.hidden_size,
                ws.moe_shared_out,
            )
        })
        .and_then(|()| {
            self.kernels
                .qwen4_moe()
                .launch_on_stream(
                    device,
                    self.stream,
                    &Qwen4MoeLaunch::AddGatedSharedExpert(AddGatedSharedExpert {
                        routed_output: ws.moe_routed_combined,
                        shared_output: ws.moe_shared_out,
                        shared_expert_gate_scales: ws.moe_shared_gate_scales,
                        token_count: tokens,
                        hidden_size: dims.hidden_size,
                        combined_output: ws.block_output,
                    }),
                    DependentLaunch::for_round_token_count(self.round.token_count),
                )
                .map_err(Qwen4CudaBackendError::MoeKernel)
        })
    }

    fn enqueue_split_linear(
        &self,
        input_rows: CudaDeviceRegion,
        weight: CudaDeviceRegion,
        row_count: NonZeroU32,
        input_column_count: NonZeroU32,
        output_segments: ProjectionOutputSegments,
    ) -> Result<(), Qwen4CudaBackendError> {
        self.kernels
            .dense_projection()
            .enqueue_on_stream(
                self.kernels.device(),
                self.stream,
                &DenseProjectionLaunch::SplitOutputLinearRows(SplitOutputLinearRows {
                    input_rows,
                    weight,
                    row_count,
                    input_column_count,
                    output_segments,
                }),
            )
            .map_err(Qwen4CudaBackendError::DenseProjectionKernel)
    }
}
