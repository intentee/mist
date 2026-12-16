use std::num::NonZeroU32;

use mist_argmax_slice_reduction::highest_vocabulary_logit_row::HighestVocabularyLogitRow;
use mist_cuda_activation_quantization_kernels::activation_quantization_launch::ActivationQuantizationLaunch;
use mist_cuda_activation_quantization_kernels::quantize_nvfp4_token_rows::QuantizeNvfp4TokenRows;
use mist_cuda_dense_projection_kernels::dense_projection_launch::DenseProjectionLaunch;
use mist_cuda_dense_projection_kernels::linear_rows::LinearRows;
use mist_cuda_dense_projection_kernels::linear_scale_silu_rows::LinearScaleSiluRows;
use mist_cuda_dense_projection_kernels::linear_stream_mix_rows::LinearStreamMixRows;
use mist_cuda_dense_projection_kernels::nvfp4_linear_rows::Nvfp4LinearRows;
use mist_cuda_dense_projection_kernels::nvfp4_weight::Nvfp4Weight;
use mist_cuda_dense_projection_kernels::projection_output_segment::ProjectionOutputSegment;
use mist_cuda_dense_projection_kernels::projection_output_segments::ProjectionOutputSegments;
use mist_cuda_dense_projection_kernels::router_and_split_output_linear_rows::RouterAndSplitOutputLinearRows;
use mist_cuda_dense_projection_kernels::split_output_linear_rows::SplitOutputLinearRows;
use mist_cuda_dense_projection_kernels::vocabulary_logit_projection::VocabularyLogitProjection;
use mist_cuda_dependent_launch::dependent_launch::DependentLaunch;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_dfloat11_kernels::decompress_dfloat11_bf16::DecompressDfloat11Bf16;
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
use mist_cuda_logit_sampling_kernels::constants::ROW_SAMPLING_CONFIG_BYTE_COUNT;
use mist_cuda_logit_sampling_kernels::constants::SAMPLED_LOGIT_RECORD_BYTE_COUNT;
use mist_cuda_logit_sampling_kernels::sample_logit_rows::SampleLogitRows;
use mist_cuda_normalization_kernels::gated_rms_norm_rows::GatedRmsNormRows;
use mist_cuda_normalization_kernels::normalization_launch::NormalizationLaunch;
use mist_cuda_quantized_activation_row_formats::nvfp4_activation_rows_and_block_scales::Nvfp4ActivationRowsAndBlockScales;
use mist_cuda_qwen4_hyper_connection_kernels::add_broadcast_to_hyper_streams::AddBroadcastToHyperStreams;
use mist_cuda_qwen4_hyper_connection_kernels::expand_hyper_streams::ExpandHyperStreams;
use mist_cuda_qwen4_hyper_connection_kernels::grouped_zero_centered_rms_norm_rows::GroupedZeroCenteredRmsNormRows;
use mist_cuda_qwen4_hyper_connection_kernels::hyper_stream_inject::HyperStreamInject;
use mist_cuda_qwen4_hyper_connection_kernels::hyper_stream_mix_from_logits::HyperStreamMixFromLogits;
use mist_cuda_qwen4_hyper_connection_kernels::qwen4_hyper_connection_launch::Qwen4HyperConnectionLaunch;
use mist_cuda_qwen4_moe_kernels::add_gated_shared_expert::AddGatedSharedExpert;
use mist_cuda_qwen4_moe_kernels::bf16_expert_linear_gathering_rows::Bf16ExpertLinearGatheringRows;
use mist_cuda_qwen4_moe_kernels::bf16_expert_linear_grouped_rows::Bf16ExpertLinearGroupedRows;
use mist_cuda_qwen4_moe_kernels::qwen4_moe_launch::Qwen4MoeLaunch;
use mist_cuda_qwen4_moe_kernels::route_tokens_with_shared_gate::RouteTokensWithSharedGate;
use mist_cuda_qwen4_ple_kernels::dequantize_fp8_ngram_rows::DequantizeFp8NgramRows;
use mist_cuda_qwen4_ple_kernels::dilated_conv1d_silu_add::DilatedConv1dSiluAdd;
use mist_cuda_qwen4_ple_kernels::qwen4_ple_launch::Qwen4PleLaunch;
use mist_cuda_qwen4_ple_kernels::signed_sqrt_gate::SignedSqrtGate;
use mist_cuda_qwen4_sparse_attention_kernels::attend_kv_ring_and_gate::AttendKvRingAndGate;
use mist_cuda_qwen4_sparse_attention_kernels::compress_index_keys::CompressIndexKeys;
use mist_cuda_qwen4_sparse_attention_kernels::prepare_index_queries::PrepareIndexQueries;
use mist_cuda_qwen4_sparse_attention_kernels::prepare_qkv_and_write_kv_pages::PrepareQkvAndWriteKvPages;
use mist_cuda_qwen4_sparse_attention_kernels::prepare_qkv_and_write_kv_ring::PrepareQkvAndWriteKvRing;
use mist_cuda_qwen4_sparse_attention_kernels::qwen4_sparse_attention_launch::Qwen4SparseAttentionLaunch;
use mist_cuda_qwen4_sparse_attention_kernels::score_and_select_key_blocks::ScoreAndSelectKeyBlocks;
use mist_cuda_qwen4_sparse_attention_kernels::sparse_attend_and_gate::SparseAttendAndGate;
use mist_cuda_routed_experts_kernels::combine_expert_outputs::CombineExpertOutputs;
use mist_cuda_routed_experts_kernels::constants::NVFP4_EXPERT_TMA_MIN_ASSIGNMENT_COUNT;
use mist_cuda_routed_experts_kernels::expert_routing::ExpertRouting;
use mist_cuda_routed_experts_kernels::expert_tiles::ExpertTiles;
use mist_cuda_routed_experts_kernels::group_expert_assignments::GroupExpertAssignments;
use mist_cuda_routed_experts_kernels::nvfp4_expert_gate_up_swiglu_quantize_rows::Nvfp4ExpertGateUpSwigluQuantizeRows;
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
use crate::dfloat11_device_matrix::Dfloat11DeviceMatrix;
use crate::dfloat11_lm_head_slice::Dfloat11LmHeadSlice;
use crate::gdn_layer_fragment_offsets::GdnLayerFragmentOffsets;
use crate::gdn_layer_weights::GdnLayerWeights;
use crate::hyper_connection_mix_weights::HyperConnectionMixWeights;
use crate::hyper_connection_weights::HyperConnectionWeights;
use crate::lm_head_weight::LmHeadWeight;
use crate::moe_layer_weights::MoeLayerWeights;
use crate::mtp_qsa_layer_weights::MtpQsaLayerWeights;
use crate::nvfp4_dense_weight::Nvfp4DenseWeight;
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
use crate::static_bf16_matrix::StaticBf16Matrix;

const HC_UP_GEMM_MIN_TOKENS: u32 = 64;

struct GdnInputRegions {
    qkv: CudaDeviceRegion,
    decay_a: CudaDeviceRegion,
    beta_b: CudaDeviceRegion,
}

struct GdnLayerLaunchParts {
    frags: GdnLayerFragmentOffsets,
    qkv_width: NonZeroU32,
    active_slots: NonZeroU32,
    delta_rule_states: DeltaRuleStates,
    chunk_coefficients: DeltaRuleChunkCoefficients,
}

#[derive(Clone, Copy)]
struct GdnSliceInputs {
    qkv: CudaDeviceRegion,
    decay_a: CudaDeviceRegion,
    beta_b: CudaDeviceRegion,
    token_positions: CudaDeviceRegion,
    heads_out: CudaDeviceRegion,
    token_count: NonZeroU32,
    sequences: SlottedSequences,
    conv_chunk_count: NonZeroU32,
    delta_rule_chunk_count: NonZeroU32,
}

#[derive(Clone, Copy)]
struct Nvfp4GateUpSwigluLaunch {
    quantized_input: Nvfp4ActivationRowsAndBlockScales,
    quantized_swiglu: Nvfp4ActivationRowsAndBlockScales,
    hidden_row_bytes: Nvfp4RowBytes,
    inter_row_bytes: Nvfp4RowBytes,
    two_inter: NonZeroU32,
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
    pub compute_token_count: NonZeroU32,
}

impl ForwardContext<'_> {
    /// Enqueues one batched MTP speculative forward pass reading input hyper-states from `ws.ple_keys`
    /// and token IDs from `ws.metadata.token_ids`, writing post-MTP hyper-states to `ws.hyper_states`
    /// and optional drafted token readouts via `mtp.final_hc_mixer` + `lm_head`.
    pub fn enqueue_mtp_forward(&self) -> Result<(), Qwen4CudaBackendError> {
        let ws = &self.pools.workspace;
        let dims = self.dimensions;
        let mtp = &self.weights.mtp;
        let tokens = self.round.token_count;

        self.enqueue_mtp_sync_kv_only()
            .and_then(|()| self.enqueue_mtp_qsa_attend_kv_ring())
            .and_then(|()| {
                NonZeroU32::new(dims.qsa_query_width())
                    .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                    .and_then(|q_width| {
                        self.enqueue_linear(
                            ws.qsa_attn_out,
                            StaticBf16Matrix::Uncompressed(mtp.qsa.o_proj),
                            self.compute_token_count,
                            q_width,
                            dims.hidden_size,
                            ws.block_output,
                        )
                    })
            })
            .and_then(|()| self.enqueue_hc_inject(&mtp.attn_hc))
            .and_then(|()| self.enqueue_hc_mix(&mtp.mlp_hc.mix, ws.block_input, tokens))
            .and_then(|()| self.enqueue_moe_layer(&mtp.moe))
            .and_then(|()| self.enqueue_hc_inject(&mtp.mlp_hc))
            .and_then(|()| self.enqueue_final_readout_with_mixer(&mtp.final_hc_mixer, true))
    }

    /// Writes MTP QSA keys and values into the bounded per-slot KV ring without running
    /// attention, output projection, or `MoE` (whose outputs are unused during prompt sync).
    pub fn enqueue_mtp_sync_kv_only(&self) -> Result<(), Qwen4CudaBackendError> {
        let ws = &self.pools.workspace;
        let dims = self.dimensions;
        let mtp = &self.weights.mtp;
        let tokens = self.round.token_count;

        tokens
            .checked_mul(dims.hyper_connection_stream_count)
            .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
            .and_then(|stream_rows| self.enqueue_mtp_input_fusion(tokens, stream_rows))
            .and_then(|()| self.enqueue_hc_mix(&mtp.attn_hc.mix, ws.block_input, tokens))
            .and_then(|()| self.enqueue_mtp_qsa_projections(&mtp.qsa))
            .and_then(|()| self.enqueue_mtp_qsa_write_kv_ring(&mtp.qsa))
    }

    /// Runs a mixed or prefill forward pass by delegating token-only compute segments to `run_piece`
    /// while executing stateful PLE, GDN recurrence, QSA attention core, and final readout eagerly.
    pub fn enqueue_piecewise_forward<TRunPiece>(
        &self,
        mut run_piece: TRunPiece,
        wait_ple: &mut dyn FnMut() -> Result<(), Qwen4CudaBackendError>,
    ) -> Result<(), Qwen4CudaBackendError>
    where
        TRunPiece: FnMut(
            usize,
            &mut dyn FnMut() -> Result<(), Qwen4CudaBackendError>,
        ) -> Result<(), Qwen4CudaBackendError>,
    {
        let layers = &self.weights.layers;
        let ple_index = self.dimensions.ple_layer_index as usize;
        let mut segment_index = 0_usize;

        let first_layer_pre = layers.first().filter(|_| ple_index > 0);
        run_piece(segment_index, &mut || {
            self.enqueue_embed_and_expand().and_then(|()| {
                first_layer_pre.map_or(Ok(()), |first_layer| {
                    self.enqueue_layer_pre_attn(first_layer)
                })
            })
        })
        .and_then(|()| {
            segment_index = segment_index.saturating_add(1);
            layers
                .iter()
                .enumerate()
                .try_for_each(|(layer_index, layer)| {
                    let ple_and_pre = if layer_index == ple_index {
                        wait_ple()
                            .and_then(|()| {
                                layer.ple.map_or(Ok(()), |ple_weights| {
                                    self.enqueue_ple_layer(&ple_weights)
                                })
                            })
                            .and_then(|()| {
                                let res = run_piece(segment_index, &mut || {
                                    self.enqueue_layer_pre_attn(layer)
                                });
                                segment_index = segment_index.saturating_add(1);
                                res
                            })
                    } else {
                        Ok(())
                    };

                    let next_layer_pre = layers
                        .get(layer_index.saturating_add(1))
                        .filter(|_| layer_index.saturating_add(1) != ple_index);

                    ple_and_pre
                        .and_then(|()| self.enqueue_layer_attn_core(&layer.attention))
                        .and_then(|()| {
                            let res = run_piece(segment_index, &mut || {
                                self.enqueue_layer_post_attn_and_moe(layer).and_then(|()| {
                                    next_layer_pre.map_or(Ok(()), |next_layer| {
                                        self.enqueue_layer_pre_attn(next_layer)
                                    })
                                })
                            });
                            segment_index = segment_index.saturating_add(1);
                            res
                        })
                })
        })
        .and_then(|()| self.enqueue_final_readout())
    }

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
        let ple_split = self.dimensions.ple_layer_index as usize;
        self.enqueue_embed_and_expand().and_then(|()| {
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
            delta_rule_states,
            chunk_coefficients,
        }: &GdnLayerLaunchParts,
        &GdnSliceInputs {
            qkv,
            decay_a,
            beta_b,
            token_positions,
            token_count,
            sequences,
            conv_chunk_count,
            delta_rule_chunk_count,
            ..
        }: &GdnSliceInputs,
    ) -> DeriveDeltaRuleInputs {
        let ws = &self.pools.workspace;
        let dims = self.dimensions;

        DeriveDeltaRuleInputs {
            convolution_and_token_gates: ConvolveChannelsAndDeriveTokenGates {
                convolution: CausalConvolveChannels {
                    inputs: qkv,
                    channel_kernels: conv1d_f32,
                    token_count,
                    sequences,
                    token_chunks: SegmentChunks {
                        chunks: ws.metadata.conv_token_chunks,
                        chunk_count: conv_chunk_count,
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
                    defer_state_update: self.round.defer_history_commit,
                },
                token_gates: DeriveDeltaRuleTokenGates {
                    gate_inputs: DeltaRuleTokenGateInputs {
                        decay_inputs: TokenRowColumns {
                            rows: decay_a,
                            row_column_count: dims.linear_attention_value_head_count,
                            first_column: 0,
                        },
                        beta_inputs: TokenRowColumns {
                            rows: beta_b,
                            row_column_count: dims.linear_attention_value_head_count,
                            first_column: 0,
                        },
                    },
                    decay_parameters: DeltaRuleDecayParameters {
                        decay_rates: decay_rates_f64,
                        dt_biases: dt_biases_f64,
                    },
                    token_count,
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
                    token_positions,
                    token_count,
                    sequences,
                    chunks: SegmentChunks {
                        chunks: ws.metadata.delta_rule_chunks,
                        chunk_count: delta_rule_chunk_count,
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
                    defer_state_update: self.round.defer_history_commit,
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

    fn build_prefill_gdn_slice(
        &self,
        decode_count: usize,
        prefill_tokens: NonZeroU32,
        prefill_sequences: NonZeroU32,
        qkv_width: NonZeroU32,
        value_width: NonZeroU32,
    ) -> Result<GdnSliceInputs, Qwen4CudaBackendError> {
        let ws = &self.pools.workspace;
        let prefill_tok_usize = prefill_tokens.get() as usize;
        let prefill_seq_usize = prefill_sequences.get() as usize;
        let qkv_row_bytes = (qkv_width.get() as usize).saturating_mul(size_of::<u16>());
        let ab_row_bytes = (self.dimensions.linear_attention_value_head_count.get() as usize)
            .saturating_mul(size_of::<u16>());
        let out_row_bytes = (value_width.get() as usize).saturating_mul(size_of::<u16>());
        let u32_bytes = size_of::<u32>();

        ws.gdn_qkv
            .sub_region(
                decode_count.saturating_mul(qkv_row_bytes),
                prefill_tok_usize.saturating_mul(qkv_row_bytes),
            )
            .and_then(|qkv| {
                ws.gdn_a
                    .sub_region(
                        decode_count.saturating_mul(ab_row_bytes),
                        prefill_tok_usize.saturating_mul(ab_row_bytes),
                    )
                    .and_then(|decay_a| {
                        ws.gdn_b
                            .sub_region(
                                decode_count.saturating_mul(ab_row_bytes),
                                prefill_tok_usize.saturating_mul(ab_row_bytes),
                            )
                            .and_then(|beta_b| {
                                ws.metadata
                                    .token_positions
                                    .sub_region(
                                        decode_count.saturating_mul(u32_bytes),
                                        prefill_tok_usize.saturating_mul(u32_bytes),
                                    )
                                    .and_then(|token_positions| {
                                        ws.gdn_heads_out
                                            .sub_region(
                                                decode_count.saturating_mul(out_row_bytes),
                                                prefill_tok_usize.saturating_mul(out_row_bytes),
                                            )
                                            .and_then(|heads_out| {
                                                ws.metadata
                                                    .sequence_token_counts
                                                    .sub_region(
                                                        decode_count.saturating_mul(u32_bytes),
                                                        prefill_seq_usize.saturating_mul(u32_bytes),
                                                    )
                                                    .and_then(|token_counts| {
                                                        ws.metadata
                                                            .sequence_slots
                                                            .sub_region(
                                                                decode_count
                                                                    .saturating_mul(u32_bytes),
                                                                prefill_seq_usize
                                                                    .saturating_mul(u32_bytes),
                                                            )
                                                            .map(|sequence_slots| GdnSliceInputs {
                                                                qkv,
                                                                decay_a,
                                                                beta_b,
                                                                token_positions,
                                                                heads_out,
                                                                token_count: prefill_tokens,
                                                                sequences: SlottedSequences {
                                                                    token_starts: ws
                                                                        .metadata
                                                                        .prefill_sequence_token_starts,
                                                                    token_counts,
                                                                    sequence_slots,
                                                                    sequence_count:
                                                                        prefill_sequences,
                                                                },
                                                                conv_chunk_count: self
                                                                    .round
                                                                    .conv_chunk_count,
                                                                delta_rule_chunk_count: self
                                                                    .round
                                                                    .delta_rule_chunk_count,
                                                            })
                                                    })
                                            })
                                    })
                            })
                    })
            })
            .map_err(Qwen4CudaBackendError::CudaDeviceRegion)
    }

    fn enqueue_decoder_layer(
        &self,
        layer: &DecoderLayerWeights,
    ) -> Result<(), Qwen4CudaBackendError> {
        let ple_res = layer
            .ple
            .map_or(Ok(()), |ple_weights| self.enqueue_ple_layer(&ple_weights));
        ple_res
            .and_then(|()| self.enqueue_layer_pre_attn(layer))
            .and_then(|()| self.enqueue_layer_attn_core(&layer.attention))
            .and_then(|()| self.enqueue_layer_post_attn_and_moe(layer))
    }

    fn enqueue_dfloat11_sliced_logits(
        &self,
        input_chunk: CudaDeviceRegion,
        chunk_rows: NonZeroU32,
        slices: &[Dfloat11LmHeadSlice],
    ) -> Result<(), Qwen4CudaBackendError> {
        let device = self.kernels.device();
        let ws = &self.pools.workspace;
        let dims = self.dimensions;
        slices.iter().try_for_each(
            |&Dfloat11LmHeadSlice {
                 matrix,
                 vocabulary_offset,
                 vocabulary_count,
             }| {
                self.materialize_static_bf16(StaticBf16Matrix::Dfloat11(matrix))
                    .and_then(|weight_region| {
                        self.kernels
                            .dense_projection()
                            .enqueue_vocabulary_logit_projection_on_stream(
                                device,
                                self.stream,
                                &VocabularyLogitProjection {
                                    rows: LinearRows {
                                        input_rows: input_chunk,
                                        weight: weight_region,
                                        row_count: chunk_rows,
                                        input_column_count: dims.hidden_size,
                                        output_column_count: vocabulary_count,
                                        output_rows: ws.logits_f32,
                                    },
                                    output_column_offset: vocabulary_offset,
                                    output_row_stride: dims.vocabulary_size,
                                },
                            )
                            .map_err(Qwen4CudaBackendError::DenseProjectionKernel)
                    })
            },
        )
    }

    fn enqueue_embed_and_expand(&self) -> Result<(), Qwen4CudaBackendError> {
        let device = self.kernels.device();
        let ws = &self.pools.workspace;
        let dims = self.dimensions;
        let tokens = self.compute_token_count;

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
                        DependentLaunch::for_round_token_count(tokens),
                    )
                    .map_err(Qwen4CudaBackendError::HyperConnectionKernel)
            })
    }

    fn enqueue_final_readout(&self) -> Result<(), Qwen4CudaBackendError> {
        self.enqueue_final_readout_with_mixer(&self.weights.final_hc_mixer, false)
    }

    fn enqueue_final_readout_with_mixer(
        &self,
        final_mixer: &HyperConnectionMixWeights,
        use_draft_nvfp4_lm_head: bool,
    ) -> Result<(), Qwen4CudaBackendError> {
        let has_standard_readout = self.round.readout_kind != RoundReadoutKind::None;
        let has_selected_readout = !self.round.selected_readout_row_indices.is_empty();
        if !has_standard_readout && !has_selected_readout {
            return Ok(());
        }

        let ws = &self.pools.workspace;
        self.enqueue_hc_mix(final_mixer, ws.block_input, self.round.token_count)
            .and_then(|()| {
                if has_standard_readout {
                    self.enqueue_standard_logit_readout(use_draft_nvfp4_lm_head)
                } else {
                    Ok(())
                }
            })
            .and_then(|()| {
                if has_selected_readout {
                    self.enqueue_selected_logit_readout()
                } else {
                    Ok(())
                }
            })
    }

    fn enqueue_gdn_post_attn(
        &self,
        &GdnLayerWeights {
            norm_f32, out_proj, ..
        }: &GdnLayerWeights,
    ) -> Result<(), Qwen4CudaBackendError> {
        let device = self.kernels.device();
        let ws = &self.pools.workspace;
        let dims = self.dimensions;
        let tokens = self.compute_token_count;

        NonZeroU32::new(dims.gdn_value_width())
            .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
            .and_then(|value_width| {
                self.kernels
                    .normalization()
                    .enqueue_on_stream(
                        device,
                        self.stream,
                        &NormalizationLaunch::GatedRmsNorm(GatedRmsNormRows {
                            input_rows: ws.gdn_heads_out,
                            gate_rows: ws.gdn_z,
                            scale: norm_f32,
                            epsilon: f64::from(dims.rms_norm_epsilon),
                            token_count: tokens,
                            heads_per_token: dims.linear_attention_value_head_count,
                            column_count: dims.linear_attention_value_head_dim,
                            output_rows: ws.gdn_gated_out,
                        }),
                        DependentLaunch::for_round_token_count(tokens),
                    )
                    .map_err(Qwen4CudaBackendError::NormalizationKernel)
                    .and_then(|()| {
                        self.enqueue_linear(
                            ws.gdn_gated_out,
                            out_proj,
                            tokens,
                            value_width,
                            dims.hidden_size,
                            ws.block_output,
                        )
                    })
            })
    }

    fn enqueue_gdn_pre_attn(
        &self,
        gdn_layer_index: usize,
        gdn: &GdnLayerWeights,
    ) -> Result<(), Qwen4CudaBackendError> {
        let dims = self.dimensions;
        NonZeroU32::new(dims.gdn_qkv_width())
            .zip(NonZeroU32::new(dims.gdn_value_width()))
            .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
            .and_then(|(qkv_width, value_width)| {
                self.gdn_input_regions(gdn_layer_index, qkv_width)
                    .and_then(|input_regions| {
                        self.enqueue_gdn_projections(gdn, qkv_width, value_width, input_regions)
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
        GdnInputRegions {
            qkv,
            decay_a,
            beta_b,
        }: GdnInputRegions,
    ) -> Result<(), Qwen4CudaBackendError> {
        let ws = &self.pools.workspace;
        let dims = self.dimensions;
        let tokens = self.compute_token_count;

        self.enqueue_split_linear(
            ws.block_input,
            in_proj_qkv_gate_decay_beta,
            tokens,
            dims.hidden_size,
            ProjectionOutputSegments::Four([
                ProjectionOutputSegment {
                    output_column_count: qkv_width,
                    output_rows: qkv,
                },
                ProjectionOutputSegment {
                    output_column_count: value_width,
                    output_rows: ws.gdn_z,
                },
                ProjectionOutputSegment {
                    output_column_count: dims.linear_attention_value_head_count,
                    output_rows: decay_a,
                },
                ProjectionOutputSegment {
                    output_column_count: dims.linear_attention_value_head_count,
                    output_rows: beta_b,
                },
            ]),
        )
    }

    fn enqueue_gdn_recurrence(
        &self,
        gdn_layer_index: usize,
        gdn: &GdnLayerWeights,
    ) -> Result<(), Qwen4CudaBackendError> {
        let ws = &self.pools.workspace;
        let dims = self.dimensions;

        NonZeroU32::new(dims.gdn_qkv_width())
            .zip(NonZeroU32::new(dims.gdn_value_width()))
            .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
            .and_then(|(qkv_width, value_width)| {
                self.gdn_input_regions(gdn_layer_index, qkv_width)
                    .and_then(|input_regions| {
                        self.build_gdn_launch_parts(gdn_layer_index, qkv_width)
                            .map(|parts| (input_regions, parts))
                    })
                    .and_then(|(input_regions, parts)| {
                        let decode_count = self.round.decode_sequence_count;
                        let total_sequences = self.round.sequence_count.get();

                        if decode_count == 0 || decode_count == total_sequences {
                            return self.enqueue_gdn_slice(
                                gdn,
                                &parts,
                                &GdnSliceInputs {
                                    qkv: input_regions.qkv,
                                    decay_a: input_regions.decay_a,
                                    beta_b: input_regions.beta_b,
                                    token_positions: ws.metadata.token_positions,
                                    heads_out: ws.gdn_heads_out,
                                    token_count: self.round.token_count,
                                    sequences: SlottedSequences {
                                        token_starts: ws.metadata.sequence_token_starts,
                                        token_counts: ws.metadata.sequence_token_counts,
                                        sequence_slots: ws.metadata.sequence_slots,
                                        sequence_count: self.round.sequence_count,
                                    },
                                    conv_chunk_count: self.round.conv_chunk_count,
                                    delta_rule_chunk_count: self.round.delta_rule_chunk_count,
                                },
                            );
                        }

                        let prefill_sequences = total_sequences.saturating_sub(decode_count);
                        let prefill_tokens =
                            self.round.token_count.get().saturating_sub(decode_count);
                        NonZeroU32::new(decode_count)
                            .zip(NonZeroU32::new(prefill_sequences))
                            .zip(NonZeroU32::new(prefill_tokens))
                            .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                            .and_then(|((decode_nz, prefill_seq_nz), prefill_tok_nz)| {
                                self.enqueue_gdn_slice(
                                    gdn,
                                    &parts,
                                    &GdnSliceInputs {
                                        qkv: ws.gdn_qkv,
                                        decay_a: ws.gdn_a,
                                        beta_b: ws.gdn_b,
                                        token_positions: ws.metadata.token_positions,
                                        heads_out: ws.gdn_heads_out,
                                        token_count: decode_nz,
                                        sequences: SlottedSequences {
                                            token_starts: ws.metadata.sequence_token_starts,
                                            token_counts: ws.metadata.sequence_token_counts,
                                            sequence_slots: ws.metadata.sequence_slots,
                                            sequence_count: decode_nz,
                                        },
                                        conv_chunk_count: decode_nz,
                                        delta_rule_chunk_count: decode_nz,
                                    },
                                )
                                .and_then(|()| {
                                    self.build_prefill_gdn_slice(
                                        decode_count as usize,
                                        prefill_tok_nz,
                                        prefill_seq_nz,
                                        qkv_width,
                                        value_width,
                                    )
                                })
                                .and_then(|prefill_slice| {
                                    self.enqueue_gdn_slice(gdn, &parts, &prefill_slice)
                                })
                            })
                    })
            })
    }

    fn enqueue_gdn_slice(
        &self,
        gdn: &GdnLayerWeights,
        parts: &GdnLayerLaunchParts,
        slice: &GdnSliceInputs,
    ) -> Result<(), Qwen4CudaBackendError> {
        let device = self.kernels.device();
        let ws = &self.pools.workspace;
        let dims = self.dimensions;
        let derive_inputs = self.build_gdn_derive_inputs(gdn, parts, slice);

        self.kernels
            .gated_delta_rule()
            .enqueue_delta_rule_inputs_on_stream(device, self.stream, &derive_inputs)
            .and_then(|()| {
                let heads_args = GatedDeltaRuleHeads {
                    token_inputs: DeltaRuleTokenInputs {
                        queries: ws.gdn_norm_q,
                        keys: ws.gdn_norm_k,
                        values: TokenRowColumns {
                            rows: ws.gdn_convolved,
                            row_column_count: parts.qkv_width,
                            first_column: dims.gdn_key_width().saturating_mul(2),
                        },
                        token_gates: ws.gdn_token_gates,
                        token_positions: slice.token_positions,
                        token_count: slice.token_count,
                    },
                    chunk_coefficients: parts.chunk_coefficients,
                    sequences: slice.sequences,
                    states: parts.delta_rule_states,
                    mid_segment_snapshot_saves: ws.empty_mid_segment_saves,
                    outputs: slice.heads_out,
                    defer_state_update: self.round.defer_history_commit,
                };
                let launch = GatedDeltaRuleLaunch::GatedDeltaRuleHeads(heads_args);
                self.kernels
                    .gated_delta_rule()
                    .enqueue_on_stream(device, self.stream, &launch)
            })
            .map_err(Qwen4CudaBackendError::GatedDeltaRuleKernel)
    }

    fn enqueue_grouped_rms_norm(
        &self,
        input_rows: CudaDeviceRegion,
        weight: CudaDeviceRegion,
        output_rows: CudaDeviceRegion,
        token_count: NonZeroU32,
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
                        token_count,
                        group_count: dims.hyper_connection_stream_count,
                        group_size: dims.hidden_size,
                        output_rows,
                    },
                ),
                DependentLaunch::for_round_token_count(token_count),
            )
            .map_err(Qwen4CudaBackendError::HyperConnectionKernel)
    }

    fn enqueue_hc_inject(
        &self,
        &HyperConnectionWeights { block_inject, .. }: &HyperConnectionWeights,
    ) -> Result<(), Qwen4CudaBackendError> {
        let ws = &self.pools.workspace;
        let dims = self.dimensions;
        let tokens = self.compute_token_count;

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
                DependentLaunch::for_round_token_count(tokens),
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
        token_count: NonZeroU32,
    ) -> Result<(), Qwen4CudaBackendError> {
        let ws = &self.pools.workspace;
        let dims = self.dimensions;

        NonZeroU32::new(dims.hyper_width())
            .zip(u16::try_from(dims.hyper_connection_stream_count.get()).ok())
            .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
            .and_then(|(hc_width, stream_count_u16)| {
                let reciprocal_streams = 1.0_f32 / f32::from(stream_count_u16);

                self.enqueue_grouped_rms_norm(
                    ws.hyper_states,
                    hc_norm,
                    ws.hyper_normed,
                    token_count,
                )
                .and_then(|()| {
                    self.enqueue_hc_mix_tensor_core(
                        input_mix_down,
                        input_mix_up,
                        output_rows,
                        hc_width,
                        reciprocal_streams,
                        token_count,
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
        tokens: NonZeroU32,
    ) -> Result<(), Qwen4CudaBackendError> {
        let device = self.kernels.device();
        let ws = &self.pools.workspace;
        let dims = self.dimensions;

        self.kernels
            .dense_projection()
            .enqueue_on_stream(
                device,
                self.stream,
                &DenseProjectionLaunch::LinearScaleSiluRows(LinearScaleSiluRows {
                    rows: LinearRows {
                        input_rows: ws.hyper_normed,
                        weight: input_mix_down,
                        row_count: tokens,
                        input_column_count: hc_width,
                        output_column_count: dims.hyper_connection_low_rank,
                        output_rows: ws.hc_silu,
                    },
                    pre_silu_scale: reciprocal_streams,
                    split_k_partials: Some(ws.hc_silu_split_k_partials),
                }),
            )
            .map_err(Qwen4CudaBackendError::DenseProjectionKernel)
            .and_then(|()| {
                if tokens.get() >= HC_UP_GEMM_MIN_TOKENS {
                    self.kernels
                        .dense_projection()
                        .enqueue_on_stream(
                            device,
                            self.stream,
                            &DenseProjectionLaunch::LinearRows(LinearRows {
                                input_rows: ws.hc_silu,
                                weight: input_mix_up,
                                row_count: tokens,
                                input_column_count: dims.hyper_connection_low_rank,
                                output_column_count: hc_width,
                                output_rows: ws.ple_keys_normed,
                            }),
                        )
                        .map_err(Qwen4CudaBackendError::DenseProjectionKernel)
                        .and_then(|()| {
                            self.kernels
                                .qwen4_hyper_connection()
                                .launch_on_stream(
                                    device,
                                    self.stream,
                                    &Qwen4HyperConnectionLaunch::HyperStreamMixFromLogits(
                                        HyperStreamMixFromLogits {
                                            mix_logits: ws.ple_keys_normed,
                                            normed_streams: ws.hyper_normed,
                                            stream_count: dims.hyper_connection_stream_count,
                                            hidden_size: dims.hidden_size,
                                            token_count: tokens,
                                            mixed_output: output_rows,
                                        },
                                    ),
                                    DependentLaunch::for_round_token_count(tokens),
                                )
                                .map_err(Qwen4CudaBackendError::HyperConnectionKernel)
                        })
                } else {
                    self.kernels
                        .dense_projection()
                        .enqueue_on_stream(
                            device,
                            self.stream,
                            &DenseProjectionLaunch::LinearStreamMixRows(LinearStreamMixRows {
                                input_rows: ws.hc_silu,
                                weight: input_mix_up,
                                normed_streams: ws.hyper_normed,
                                stream_count: dims.hyper_connection_stream_count,
                                hidden_size: dims.hidden_size,
                                low_rank: dims.hyper_connection_low_rank,
                                row_count: tokens,
                                output_rows,
                            }),
                        )
                        .map_err(Qwen4CudaBackendError::DenseProjectionKernel)
                }
            })
    }

    fn enqueue_layer_attn_core(
        &self,
        attention: &AttentionLayerWeights,
    ) -> Result<(), Qwen4CudaBackendError> {
        match *attention {
            AttentionLayerWeights::Gdn {
                gdn_layer_index,
                weights,
            } => self.enqueue_gdn_recurrence(gdn_layer_index, &weights),
            AttentionLayerWeights::Qsa {
                qsa_layer_index,
                weights,
            } => self.enqueue_qsa_attention_core(qsa_layer_index, &weights),
        }
    }

    fn enqueue_layer_post_attn_and_moe(
        &self,
        DecoderLayerWeights {
            attn_hc,
            attention,
            mlp_hc,
            moe,
            ..
        }: &DecoderLayerWeights,
    ) -> Result<(), Qwen4CudaBackendError> {
        let ws = &self.pools.workspace;
        let post_attn = match *attention {
            AttentionLayerWeights::Gdn { weights, .. } => self.enqueue_gdn_post_attn(&weights),
            AttentionLayerWeights::Qsa { weights, .. } => self.enqueue_qsa_post_attn(&weights),
        };
        post_attn
            .and_then(|()| self.enqueue_hc_inject(attn_hc))
            .and_then(|()| {
                self.enqueue_hc_mix(&mlp_hc.mix, ws.block_input, self.compute_token_count)
            })
            .and_then(|()| self.enqueue_moe_layer(moe))
            .and_then(|()| self.enqueue_hc_inject(mlp_hc))
    }

    fn enqueue_layer_pre_attn(
        &self,
        DecoderLayerWeights {
            attn_hc, attention, ..
        }: &DecoderLayerWeights,
    ) -> Result<(), Qwen4CudaBackendError> {
        let ws = &self.pools.workspace;
        self.enqueue_hc_mix(&attn_hc.mix, ws.block_input, self.compute_token_count)
            .and_then(|()| match *attention {
                AttentionLayerWeights::Gdn {
                    gdn_layer_index,
                    weights,
                } => self.enqueue_gdn_pre_attn(gdn_layer_index, &weights),
                AttentionLayerWeights::Qsa {
                    qsa_layer_index,
                    weights,
                } => self.enqueue_qsa_projections(&weights, Some(qsa_layer_index)),
            })
    }

    fn enqueue_linear(
        &self,
        input_rows: CudaDeviceRegion,
        weight: StaticBf16Matrix,
        row_count: NonZeroU32,
        input_column_count: NonZeroU32,
        output_column_count: NonZeroU32,
        output_rows: CudaDeviceRegion,
    ) -> Result<(), Qwen4CudaBackendError> {
        self.materialize_static_bf16(weight)
            .and_then(|weight_region| {
                self.kernels
                    .dense_projection()
                    .enqueue_on_stream(
                        self.kernels.device(),
                        self.stream,
                        &DenseProjectionLaunch::LinearRows(LinearRows {
                            input_rows,
                            weight: weight_region,
                            row_count,
                            input_column_count,
                            output_column_count,
                            output_rows,
                        }),
                    )
                    .map_err(Qwen4CudaBackendError::DenseProjectionKernel)
            })
    }

    fn enqueue_logit_projection_chunk(
        &self,
        input_chunk: CudaDeviceRegion,
        chunk_rows: NonZeroU32,
        use_draft_nvfp4_lm_head: bool,
    ) -> Result<(), Qwen4CudaBackendError> {
        let device = self.kernels.device();
        let ws = &self.pools.workspace;
        let dims = self.dimensions;

        if use_draft_nvfp4_lm_head
            && let Some(Nvfp4DenseWeight {
                packed_rows,
                block_scale_rows,
                input_global_scale,
                accumulator_scale,
                row_bytes,
            }) = self.weights.mtp_draft_lm_head
        {
            let quantized_rows = Nvfp4ActivationRowsAndBlockScales {
                packed_code_rows: ws.moe_quantized_input_packed,
                block_scale_rows: ws.moe_quantized_input_scales,
            };
            return self
                .kernels
                .activation_quantization()
                .enqueue_on_stream(
                    device,
                    self.stream,
                    &ActivationQuantizationLaunch::QuantizeNvfp4TokenRows(QuantizeNvfp4TokenRows {
                        input_rows: input_chunk,
                        token_count: chunk_rows,
                        row_bytes,
                        input_global_scale,
                        quantized_rows,
                    }),
                    DependentLaunch::for_round_token_count(chunk_rows),
                )
                .map_err(Qwen4CudaBackendError::ActivationQuantizationKernel)
                .and_then(|()| {
                    self.kernels
                        .dense_projection()
                        .enqueue_on_stream(
                            device,
                            self.stream,
                            &DenseProjectionLaunch::Nvfp4LogitRows(Nvfp4LinearRows {
                                input_rows: quantized_rows,
                                weight: Nvfp4Weight {
                                    packed_rows,
                                    block_scale_rows,
                                },
                                accumulator_scales: accumulator_scale,
                                output_columns_per_accumulator_scale: dims.vocabulary_size,
                                row_count: chunk_rows,
                                input_row_bytes: row_bytes,
                                output_column_count: dims.vocabulary_size,
                                output_rows: ws.logits_f32,
                            }),
                        )
                        .map_err(Qwen4CudaBackendError::DenseProjectionKernel)
                });
        }

        match &self.weights.lm_head {
            LmHeadWeight::Uncompressed(lm_head_weight) => self
                .kernels
                .dense_projection()
                .enqueue_vocabulary_logit_projection_on_stream(
                    device,
                    self.stream,
                    &VocabularyLogitProjection::full_rows(LinearRows {
                        input_rows: input_chunk,
                        weight: *lm_head_weight,
                        row_count: chunk_rows,
                        input_column_count: dims.hidden_size,
                        output_column_count: dims.vocabulary_size,
                        output_rows: ws.logits_f32,
                    }),
                )
                .map_err(Qwen4CudaBackendError::DenseProjectionKernel),
            LmHeadWeight::Dfloat11Sliced(slices) => {
                self.enqueue_dfloat11_sliced_logits(input_chunk, chunk_rows, slices)
            }
        }
    }

    fn enqueue_moe_layer(&self, moe: &MoeLayerWeights) -> Result<(), Qwen4CudaBackendError> {
        let device = self.kernels.device();
        let ws = &self.pools.workspace;
        let dims = self.dimensions;
        let tokens = self.compute_token_count;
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
            router_and_shared_gate_up_proj,
            shared_expert_gate,
            ..
        }: &MoeLayerWeights,
        routing: ExpertRouting,
        expert_tiles: ExpertTiles,
    ) -> Result<(), Qwen4CudaBackendError> {
        let device = self.kernels.device();
        let ws = &self.pools.workspace;
        let dims = self.dimensions;
        let tokens = self.compute_token_count;

        self.materialize_static_bf16(router_and_shared_gate_up_proj)
            .and_then(|weight_region| {
                self.kernels
                    .dense_projection()
                    .enqueue_on_stream(
                        device,
                        self.stream,
                        &DenseProjectionLaunch::RouterAndSplitOutputLinearRows(
                            RouterAndSplitOutputLinearRows {
                                input_rows: ws.block_input,
                                weight: weight_region,
                                row_count: tokens,
                                input_column_count: dims.hidden_size,
                                router_column_count: dims.routed_expert_count,
                                router_logits: ws.moe_router_logits,
                                output_segments: ProjectionOutputSegments::Two([
                                    ProjectionOutputSegment {
                                        output_column_count: dims.shared_expert_intermediate_size,
                                        output_rows: ws.moe_shared_gate,
                                    },
                                    ProjectionOutputSegment {
                                        output_column_count: dims.shared_expert_intermediate_size,
                                        output_rows: ws.moe_shared_up,
                                    },
                                ]),
                            },
                        ),
                    )
                    .map_err(Qwen4CudaBackendError::DenseProjectionKernel)
            })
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
                        DependentLaunch::for_round_token_count(tokens),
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
                            block_histograms: ws.moe_block_histograms,
                            expert_tiles,
                        }),
                    )
                    .map_err(Qwen4CudaBackendError::RoutedExpertsKernel)
            })
    }

    fn enqueue_mtp_input_fusion(
        &self,
        tokens: NonZeroU32,
        stream_rows: NonZeroU32,
    ) -> Result<(), Qwen4CudaBackendError> {
        let device = self.kernels.device();
        let ws = &self.pools.workspace;
        let dims = self.dimensions;
        let mtp = &self.weights.mtp;

        self.enqueue_grouped_rms_norm(ws.ple_keys, mtp.pre_fc_norm_hidden, ws.hyper_normed, tokens)
            .and_then(|()| {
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
            })
            .and_then(|()| {
                self.kernels
                    .qwen4_hyper_connection()
                    .launch_on_stream(
                        device,
                        self.stream,
                        &Qwen4HyperConnectionLaunch::GroupedZeroCenteredRmsNormRows(
                            GroupedZeroCenteredRmsNormRows {
                                input_rows: ws.embedded_rows,
                                unit_offset_weight: mtp.pre_fc_norm_embedding,
                                epsilon: f64::from(dims.rms_norm_epsilon),
                                token_count: tokens,
                                group_count: NonZeroU32::MIN,
                                group_size: dims.hidden_size,
                                output_rows: ws.block_input,
                            },
                        ),
                        DependentLaunch::for_round_token_count(tokens),
                    )
                    .map_err(Qwen4CudaBackendError::HyperConnectionKernel)
            })
            .and_then(|()| {
                self.enqueue_linear(
                    ws.hyper_normed,
                    StaticBf16Matrix::Uncompressed(mtp.fc_hidden),
                    stream_rows,
                    dims.hidden_size,
                    dims.hidden_size,
                    ws.hyper_states,
                )
            })
            .and_then(|()| {
                self.enqueue_linear(
                    ws.block_input,
                    StaticBf16Matrix::Uncompressed(mtp.fc_embedding),
                    tokens,
                    dims.hidden_size,
                    dims.hidden_size,
                    ws.block_output,
                )
            })
            .and_then(|()| {
                self.kernels
                    .qwen4_hyper_connection()
                    .launch_on_stream(
                        device,
                        self.stream,
                        &Qwen4HyperConnectionLaunch::AddBroadcastToHyperStreams(
                            AddBroadcastToHyperStreams {
                                stream_rows: ws.hyper_states,
                                broadcast_rows: ws.block_output,
                                stream_count: dims.hyper_connection_stream_count,
                                hidden_size: dims.hidden_size,
                                token_count: tokens,
                                output_rows: ws.hyper_states,
                            },
                        ),
                        DependentLaunch::for_round_token_count(tokens),
                    )
                    .map_err(Qwen4CudaBackendError::HyperConnectionKernel)
            })
    }

    fn enqueue_mtp_qsa_attend_kv_ring(&self) -> Result<(), Qwen4CudaBackendError> {
        let ws = &self.pools.workspace;
        let dims = self.dimensions;
        let tokens = self.round.token_count;
        let token_slots = if self.round.token_count == self.round.sequence_count {
            ws.metadata.sequence_slots
        } else {
            ws.metadata.token_slots
        };
        let dep = DependentLaunch::for_round_token_count(tokens);

        self.kernels
            .qwen4_sparse_attention()
            .launch_on_stream(
                self.kernels.device(),
                self.stream,
                &Qwen4SparseAttentionLaunch::AttendKvRingAndGate(AttendKvRingAndGate {
                    prepared_queries: ws.qsa_prepared_q,
                    attention_gate_rows: ws.qsa_gate,
                    key_ring: self.pools.mtp_kv_ring_keys,
                    value_ring: self.pools.mtp_kv_ring_values,
                    token_slots,
                    token_positions: ws.metadata.token_positions,
                    slot_min_valid_kv_positions: self.pools.mtp_kv_ring_min_valid_positions,
                    query_head_count: dims.full_attention_query_head_count,
                    kv_head_count: dims.full_attention_kv_head_count,
                    head_dim: dims.full_attention_head_dim,
                    slot_count: self.pools.total_active_slots,
                    ring_capacity: self.pools.mtp_kv_ring_capacity,
                    effective_window: self.pools.mtp_kv_effective_window,
                    token_count: tokens,
                    attention_output: ws.qsa_attn_out,
                    kv_position_offset: 1,
                }),
                dep,
            )
            .map_err(Qwen4CudaBackendError::SparseAttentionKernel)
    }

    fn enqueue_mtp_qsa_projections(
        &self,
        &MtpQsaLayerWeights { in_proj_qkv, .. }: &MtpQsaLayerWeights,
    ) -> Result<(), Qwen4CudaBackendError> {
        let ws = &self.pools.workspace;
        let dims = self.dimensions;
        let tokens = self.compute_token_count;

        NonZeroU32::new(dims.qsa_query_width().saturating_mul(2))
            .zip(NonZeroU32::new(dims.qsa_kv_width()))
            .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
            .and_then(|(q_gate_width, kv_width)| {
                self.enqueue_split_linear(
                    ws.block_input,
                    StaticBf16Matrix::Uncompressed(in_proj_qkv),
                    tokens,
                    dims.hidden_size,
                    ProjectionOutputSegments::Three([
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
                    ]),
                )
            })
    }

    fn enqueue_mtp_qsa_write_kv_ring(
        &self,
        &MtpQsaLayerWeights { q_norm, k_norm, .. }: &MtpQsaLayerWeights,
    ) -> Result<(), Qwen4CudaBackendError> {
        let ws = &self.pools.workspace;
        let dims = self.dimensions;
        let tokens = self.round.token_count;
        let token_slots = if self.round.token_count == self.round.sequence_count {
            ws.metadata.sequence_slots
        } else {
            ws.metadata.token_slots
        };
        let dep = DependentLaunch::for_round_token_count(tokens);

        self.kernels
            .qwen4_sparse_attention()
            .launch_on_stream(
                self.kernels.device(),
                self.stream,
                &Qwen4SparseAttentionLaunch::PrepareQkvAndWriteKvRing(PrepareQkvAndWriteKvRing {
                    query_gate_rows: ws.qsa_q_gate,
                    raw_keys: ws.qsa_k,
                    raw_values: ws.qsa_v,
                    query_norm_weight: q_norm,
                    key_norm_weight: k_norm,
                    rotary_inv_freq: self.weights.rotary_inv_freq_f32,
                    token_slots,
                    token_positions: ws.metadata.token_positions,
                    epsilon: f64::from(dims.rms_norm_epsilon),
                    query_head_count: dims.full_attention_query_head_count,
                    kv_head_count: dims.full_attention_kv_head_count,
                    head_dim: dims.full_attention_head_dim,
                    rotary_dim: dims.full_attention_rotary_dim,
                    slot_count: self.pools.total_active_slots,
                    ring_capacity: self.pools.mtp_kv_ring_capacity,
                    token_count: tokens,
                    prepared_queries: ws.qsa_prepared_q,
                    attention_gate_rows: ws.qsa_gate,
                    key_ring: self.pools.mtp_kv_ring_keys,
                    value_ring: self.pools.mtp_kv_ring_values,
                    kv_position_offset: 1,
                }),
                dep,
            )
            .map_err(Qwen4CudaBackendError::SparseAttentionKernel)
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
                self.enqueue_grouped_rms_norm(
                    ws.ple_gated_values,
                    norm_conv,
                    ws.ple_conv_input,
                    tokens,
                )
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
                            defer_state_update: self.round.defer_history_commit,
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

        let total_slots = self.pools.total_active_slots;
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
                        self.enqueue_grouped_rms_norm(
                            ws.ple_keys,
                            norm_key,
                            ws.ple_keys_normed,
                            tokens,
                        )
                    })
                    .and_then(|()| {
                        self.enqueue_grouped_rms_norm(
                            ws.hyper_states,
                            norm_query,
                            ws.ple_queries_normed,
                            tokens,
                        )
                    })
                    .and_then(|()| {
                        self.enqueue_ple_conv_and_gate(conv1d, norm_conv, hc_width, total_slots)
                    })
            })
    }

    fn enqueue_qsa_attention_core(
        &self,
        qsa_layer_index: usize,
        qsa: &QsaLayerWeights,
    ) -> Result<(), Qwen4CudaBackendError> {
        let dims = self.dimensions;
        let cap = self.capacity;

        NonZeroU32::new(cap.key_blocks_per_kv_page(dims))
            .zip(self.pools.kv_layers.get(qsa_layer_index).copied())
            .zip(self.pools.qsa_tail_states.get(qsa_layer_index).copied())
            .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
            .and_then(|((key_blocks_per_page, kv_pages), tail_states)| {
                self.qsa_index_qk_region(Some(qsa_layer_index))
                    .and_then(|index_qk_rows| {
                        self.enqueue_qsa_prep_qkv(qsa, kv_pages, 0)
                            .and_then(|()| {
                                self.enqueue_qsa_indexer(
                                    qsa,
                                    index_qk_rows,
                                    kv_pages,
                                    tail_states,
                                    key_blocks_per_page,
                                    0,
                                )
                            })
                            .and_then(|()| self.enqueue_qsa_sparse_attend(kv_pages, 0))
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
        index_qk_rows: CudaDeviceRegion,
        QsaLayerKvPages {
            compressed_keys, ..
        }: QsaLayerKvPages,
        tail_states: CudaDeviceRegion,
        key_blocks_per_page: NonZeroU32,
        kv_position_offset: u32,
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
                    index_qk_rows,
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
                            index_qk_rows,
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
                            compressed_key_page_stride_elements: self
                                .pools
                                .page_stride_bf16_elements,
                            page_count: self.pools.total_kv_pages,
                            slot_count: self.pools.total_active_slots,
                            sequence_count: self.round.sequence_count,
                            total_token_count: tokens,
                            defer_tail_update: self.round.defer_history_commit,
                            kv_position_offset,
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
                                compressed_key_page_stride_elements: self
                                    .pools
                                    .page_stride_bf16_elements,
                                page_count: self.pools.total_kv_pages,
                                token_count: tokens,
                                selected_key_block_counts: ws.qsa_selected_counts,
                                selected_key_block_indices: ws.qsa_selected_indices,
                                kv_position_offset,
                            },
                        ),
                        DependentLaunch::for_round_token_count(self.round.token_count),
                    )
                    .map_err(Qwen4CudaBackendError::SparseAttentionKernel)
            })
    }

    fn enqueue_qsa_post_attn(
        &self,
        &QsaLayerWeights { o_proj, .. }: &QsaLayerWeights,
    ) -> Result<(), Qwen4CudaBackendError> {
        let ws = &self.pools.workspace;
        let dims = self.dimensions;
        NonZeroU32::new(dims.qsa_query_width())
            .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
            .and_then(|q_width| {
                self.enqueue_linear(
                    ws.qsa_attn_out,
                    o_proj,
                    self.compute_token_count,
                    q_width,
                    dims.hidden_size,
                    ws.block_output,
                )
            })
    }

    fn enqueue_qsa_prep_qkv(
        &self,
        &QsaLayerWeights { q_norm, k_norm, .. }: &QsaLayerWeights,
        QsaLayerKvPages { keys, values, .. }: QsaLayerKvPages,
        kv_position_offset: u32,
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
                    kv_page_stride_elements: self.pools.page_stride_bf16_elements,
                    page_count: self.pools.total_kv_pages,
                    token_count: self.round.token_count,
                    prepared_queries: ws.qsa_prepared_q,
                    attention_gate_rows: ws.qsa_gate,
                    key_pages: keys,
                    value_pages: values,
                    kv_position_offset,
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
        verify_qsa_layer_index: Option<usize>,
    ) -> Result<(), Qwen4CudaBackendError> {
        let ws = &self.pools.workspace;
        let dims = self.dimensions;
        let tokens = self.compute_token_count;

        NonZeroU32::new(dims.qsa_query_width().saturating_mul(2))
            .zip(NonZeroU32::new(dims.qsa_kv_width()))
            .zip(NonZeroU32::new(dims.qsa_indexer_qk_width()))
            .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
            .and_then(|((q_gate_width, kv_width), idx_qk_width)| {
                self.qsa_index_qk_region(verify_qsa_layer_index)
                    .and_then(|index_qk_output| {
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
                                    output_rows: index_qk_output,
                                },
                            ]),
                        )
                    })
            })
    }

    fn enqueue_qsa_sparse_attend(
        &self,
        QsaLayerKvPages { keys, values, .. }: QsaLayerKvPages,
        kv_position_offset: u32,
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
                    kv_page_stride_elements: self.pools.page_stride_bf16_elements,
                    page_count: self.pools.total_kv_pages,
                    token_count: self.round.token_count,
                    attention_output: ws.qsa_attn_out,
                    kv_position_offset,
                }),
                DependentLaunch::for_round_token_count(self.round.token_count),
            )
            .map_err(Qwen4CudaBackendError::SparseAttentionKernel)
    }

    fn enqueue_readout_reduction_chunk(
        &self,
        row_offset: usize,
        chunk_rows: NonZeroU32,
    ) -> Result<(), Qwen4CudaBackendError> {
        let device = self.kernels.device();
        let ws = &self.pools.workspace;
        let dims = self.dimensions;
        let chunk_len = chunk_rows.get() as usize;
        match self.round.readout_kind {
            RoundReadoutKind::HighestLogit => {
                let row_bytes = HighestVocabularyLogitRow::row_byte_count();
                ws.highest_logits
                    .sub_region(
                        row_offset.saturating_mul(row_bytes),
                        chunk_len.saturating_mul(row_bytes),
                    )
                    .map_err(Qwen4CudaBackendError::CudaDeviceRegion)
                    .and_then(|highest_chunk| {
                        self.kernels
                            .logit_argmax()
                            .enqueue_on_stream(
                                device,
                                self.stream,
                                HighestVocabularyLogitRows {
                                    logit_rows: ws.logits_f32,
                                    vocabulary_token_bits: self.vocabulary_token_bits,
                                    row_count: chunk_rows,
                                    logit_row_width: dims.vocabulary_size,
                                    highest_logits: highest_chunk,
                                },
                            )
                            .map_err(Qwen4CudaBackendError::LogitArgmaxKernel)
                    })
            }
            RoundReadoutKind::GpuSampled => {
                let mask_row_bytes = self
                    .pools
                    .vocabulary_bitmask_words
                    .saturating_mul(size_of::<u32>());
                ws.sampling_row_allowed_bitmasks
                    .sub_region(
                        row_offset.saturating_mul(mask_row_bytes),
                        chunk_len.saturating_mul(mask_row_bytes),
                    )
                    .and_then(|masks_chunk| {
                        ws.sampling_row_configs
                            .sub_region(
                                row_offset.saturating_mul(ROW_SAMPLING_CONFIG_BYTE_COUNT),
                                chunk_len.saturating_mul(ROW_SAMPLING_CONFIG_BYTE_COUNT),
                            )
                            .and_then(|configs_chunk| {
                                ws.sampled_logit_records
                                    .sub_region(
                                        row_offset.saturating_mul(SAMPLED_LOGIT_RECORD_BYTE_COUNT),
                                        chunk_len.saturating_mul(SAMPLED_LOGIT_RECORD_BYTE_COUNT),
                                    )
                                    .map(|records_chunk| {
                                        (masks_chunk, configs_chunk, records_chunk)
                                    })
                            })
                    })
                    .map_err(Qwen4CudaBackendError::CudaDeviceRegion)
                    .and_then(|(masks_chunk, configs_chunk, records_chunk)| {
                        self.kernels
                            .logit_sampling()
                            .enqueue_on_stream(
                                device,
                                self.stream,
                                SampleLogitRows {
                                    logit_rows: ws.logits_f32,
                                    vocabulary_token_bits: self.vocabulary_token_bits,
                                    row_allowed_bitmasks: masks_chunk,
                                    row_disallowed_token_ids: ws.sampling_row_disallowed_token_ids,
                                    row_configs: configs_chunk,
                                    pass1_partials: ws.sampling_pass1_partials,
                                    row_count: chunk_rows,
                                    logit_row_width: dims.vocabulary_size,
                                    sampled_records: records_chunk,
                                },
                            )
                            .map_err(Qwen4CudaBackendError::LogitSamplingKernel)
                    })
            }
            RoundReadoutKind::FullLogits | RoundReadoutKind::None => Ok(()),
        }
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
                                token_count: self.compute_token_count,
                                assignment_count,
                                input_column_count: dims.hidden_size,
                                output_column_count: two_inter,
                                output_rows: ws.moe_routed_gate_up,
                            },
                        ),
                        DependentLaunch::for_round_token_count(self.compute_token_count),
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
                                DependentLaunch::for_round_token_count(self.compute_token_count),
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
                                DependentLaunch::for_round_token_count(self.compute_token_count),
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
        let tokens = self.compute_token_count;

        Nvfp4RowBytes::of_input_columns(dims.hidden_size)
            .zip(Nvfp4RowBytes::of_input_columns(
                dims.routed_expert_intermediate_size,
            ))
            .zip(NonZeroU32::new(
                dims.routed_expert_intermediate_size.get().saturating_mul(2),
            ))
            .ok_or(Qwen4CudaBackendError::InvalidConfiguration {
                reason: "MoE hidden or intermediate size is not a valid NVFP4 row width",
            })
            .and_then(|((hidden_row_bytes, inter_row_bytes), two_inter)| {
                let quantized_input = Nvfp4ActivationRowsAndBlockScales {
                    packed_code_rows: ws.moe_quantized_input_packed,
                    block_scale_rows: ws.moe_quantized_input_scales,
                };
                let quantized_swiglu = Nvfp4ActivationRowsAndBlockScales {
                    packed_code_rows: ws.moe_routed_swiglu_packed,
                    block_scale_rows: ws.moe_routed_swiglu_scales,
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
                        DependentLaunch::for_round_token_count(tokens),
                    )
                    .map_err(Qwen4CudaBackendError::ActivationQuantizationKernel)
                    .and_then(|()| {
                        self.enqueue_routed_nvfp4_gate_up_swiglu(
                            routing,
                            expert_tiles,
                            assignment_count,
                            args,
                            &Nvfp4GateUpSwigluLaunch {
                                quantized_input,
                                quantized_swiglu,
                                hidden_row_bytes,
                                inter_row_bytes,
                                two_inter,
                            },
                        )
                    })
                    .and_then(|()| {
                        self.enqueue_routed_nvfp4_down(
                            routing,
                            expert_tiles,
                            assignment_count,
                            args,
                            quantized_swiglu,
                            inter_row_bytes,
                        )
                    })
            })
    }

    fn enqueue_routed_nvfp4_down(
        &self,
        routing: ExpertRouting,
        expert_tiles: ExpertTiles,
        assignment_count: NonZeroU32,
        &Nvfp4RoutedArgs {
            down_packed,
            down_block_scales,
            down_accumulator_scales,
            ..
        }: &Nvfp4RoutedArgs,
        quantized_swiglu: Nvfp4ActivationRowsAndBlockScales,
        inter_row_bytes: Nvfp4RowBytes,
    ) -> Result<(), Qwen4CudaBackendError> {
        let dims = self.dimensions;
        self.kernels
            .routed_experts()
            .enqueue_on_stream(
                self.kernels.device(),
                self.stream,
                &RoutedExpertsLaunch::Nvfp4ExpertLinearRows(Nvfp4ExpertLinearRows {
                    input_rows: Nvfp4ExpertInputRows::GroupedRows(quantized_swiglu),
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
                    output_rows: self.pools.workspace.moe_routed_down,
                }),
            )
            .map_err(Qwen4CudaBackendError::RoutedExpertsKernel)
    }

    fn enqueue_routed_nvfp4_gate_up_swiglu(
        &self,
        routing: ExpertRouting,
        expert_tiles: ExpertTiles,
        assignment_count: NonZeroU32,
        &Nvfp4RoutedArgs {
            gate_up_packed,
            gate_up_block_scales,
            gate_up_accumulator_scales,
            down_input_global_scales,
            ..
        }: &Nvfp4RoutedArgs,
        &Nvfp4GateUpSwigluLaunch {
            quantized_input,
            quantized_swiglu,
            hidden_row_bytes,
            inter_row_bytes,
            two_inter,
        }: &Nvfp4GateUpSwigluLaunch,
    ) -> Result<(), Qwen4CudaBackendError> {
        let device = self.kernels.device();
        let ws = &self.pools.workspace;
        let dims = self.dimensions;
        let tokens = self.compute_token_count;

        if assignment_count.get() < NVFP4_EXPERT_TMA_MIN_ASSIGNMENT_COUNT {
            return self
                .kernels
                .routed_experts()
                .enqueue_on_stream(
                    device,
                    self.stream,
                    &RoutedExpertsLaunch::Nvfp4ExpertGateUpSwigluQuantizeRows(
                        Nvfp4ExpertGateUpSwigluQuantizeRows {
                            token_rows: quantized_input,
                            token_count: tokens,
                            grouped_row_token_indices: ws.moe_grouped_row_token_indices,
                            weights: Nvfp4ExpertWeights {
                                packed_rows: gate_up_packed,
                                block_scale_rows: gate_up_block_scales,
                                accumulator_scales: gate_up_accumulator_scales,
                                output_columns_per_accumulator_scale: dims
                                    .routed_expert_intermediate_size,
                            },
                            expert_down_input_global_scales: down_input_global_scales,
                            routing,
                            expert_tiles,
                            assignment_count,
                            input_row_bytes: hidden_row_bytes,
                            intermediate_row_bytes: inter_row_bytes,
                            quantized_rows: quantized_swiglu,
                        },
                    ),
                )
                .map_err(Qwen4CudaBackendError::RoutedExpertsKernel);
        }

        self.kernels
            .routed_experts()
            .enqueue_on_stream(
                device,
                self.stream,
                &RoutedExpertsLaunch::Nvfp4ExpertLinearRows(Nvfp4ExpertLinearRows {
                    input_rows: Nvfp4ExpertInputRows::TokenRows {
                        token_rows: quantized_input,
                        token_count: tokens,
                        grouped_row_token_indices: ws.moe_grouped_row_token_indices,
                    },
                    weights: Nvfp4ExpertWeights {
                        packed_rows: gate_up_packed,
                        block_scale_rows: gate_up_block_scales,
                        accumulator_scales: gate_up_accumulator_scales,
                        output_columns_per_accumulator_scale: dims.routed_expert_intermediate_size,
                    },
                    routing,
                    expert_tiles,
                    assignment_count,
                    input_row_bytes: hidden_row_bytes,
                    output_column_count: two_inter,
                    output_rows: ws.moe_routed_gate_up,
                }),
            )
            .and_then(|()| {
                self.kernels.routed_experts().enqueue_on_stream(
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
            })
            .map_err(Qwen4CudaBackendError::RoutedExpertsKernel)
    }

    fn enqueue_selected_logit_readout(&self) -> Result<(), Qwen4CudaBackendError> {
        let device = self.kernels.device();
        let ws = &self.pools.workspace;
        let dims = self.dimensions;
        u32::try_from(self.round.selected_readout_row_indices.len())
            .ok()
            .and_then(NonZeroU32::new)
            .zip(
                u32::try_from(self.round.selected_logit_union_token_ids.len())
                    .ok()
                    .and_then(NonZeroU32::new),
            )
            .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
            .and_then(|(readout_count, selected_column_count)| {
                let is_identity_readout = readout_count == self.round.token_count
                    && self
                        .round
                        .selected_readout_row_indices
                        .iter()
                        .enumerate()
                        .all(|(idx, &row)| row as usize == idx);

                let input_rows_res = if is_identity_readout {
                    Ok(ws.block_input)
                } else {
                    self.kernels
                        .embedding_lookup()
                        .enqueue_on_stream(
                            device,
                            self.stream,
                            &EmbeddingLookupLaunch::GatherEmbeddingRows(GatherEmbeddingRows {
                                embedding_rows: ws.block_input,
                                embedding_row_count: self.round.token_count,
                                column_count: dims.hidden_size,
                                token_ids: ws.metadata.selected_readout_row_indices,
                                token_count: readout_count,
                                gathered_rows: ws.readout_hidden,
                            }),
                        )
                        .map_err(Qwen4CudaBackendError::EmbeddingLookupKernel)
                        .map(|()| ws.readout_hidden)
                };

                input_rows_res.and_then(|selected_input_rows| {
                    self.gather_selected_lm_head_weights(selected_column_count)
                        .and_then(|()| {
                            self.kernels
                                .dense_projection()
                                .enqueue_vocabulary_logit_projection_on_stream(
                                    device,
                                    self.stream,
                                    &VocabularyLogitProjection::full_rows(LinearRows {
                                        input_rows: selected_input_rows,
                                        weight: ws.selected_lm_head_weight,
                                        row_count: readout_count,
                                        input_column_count: dims.hidden_size,
                                        output_column_count: selected_column_count,
                                        output_rows: ws.selected_logits_f32,
                                    }),
                                )
                                .map_err(Qwen4CudaBackendError::DenseProjectionKernel)
                        })
                })
            })
    }

    fn enqueue_shared_expert_and_add(
        &self,
        &MoeLayerWeights {
            shared_expert_down_proj,
            ..
        }: &MoeLayerWeights,
    ) -> Result<(), Qwen4CudaBackendError> {
        let device = self.kernels.device();
        let ws = &self.pools.workspace;
        let dims = self.dimensions;
        let tokens = self.compute_token_count;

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
                DependentLaunch::for_round_token_count(tokens),
            )
            .map_err(Qwen4CudaBackendError::SwigluKernel)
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
                        DependentLaunch::for_round_token_count(tokens),
                    )
                    .map_err(Qwen4CudaBackendError::MoeKernel)
            })
    }

    fn enqueue_split_linear(
        &self,
        input_rows: CudaDeviceRegion,
        weight: StaticBf16Matrix,
        row_count: NonZeroU32,
        input_column_count: NonZeroU32,
        output_segments: ProjectionOutputSegments,
    ) -> Result<(), Qwen4CudaBackendError> {
        self.materialize_static_bf16(weight)
            .and_then(|weight_region| {
                self.kernels
                    .dense_projection()
                    .enqueue_on_stream(
                        self.kernels.device(),
                        self.stream,
                        &DenseProjectionLaunch::SplitOutputLinearRows(SplitOutputLinearRows {
                            input_rows,
                            weight: weight_region,
                            row_count,
                            input_column_count,
                            output_segments,
                        }),
                    )
                    .map_err(Qwen4CudaBackendError::DenseProjectionKernel)
            })
    }

    fn enqueue_standard_logit_readout(
        &self,
        use_draft_nvfp4_lm_head: bool,
    ) -> Result<(), Qwen4CudaBackendError> {
        let device = self.kernels.device();
        let ws = &self.pools.workspace;
        let dims = self.dimensions;
        u32::try_from(self.round.readout_row_indices.len())
            .ok()
            .and_then(NonZeroU32::new)
            .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
            .and_then(|readout_count| {
                let is_identity_readout = readout_count == self.round.token_count
                    && self
                        .round
                        .readout_row_indices
                        .iter()
                        .enumerate()
                        .all(|(idx, &row)| row as usize == idx);

                let input_rows_res = if is_identity_readout {
                    Ok(ws.block_input)
                } else {
                    self.kernels
                        .embedding_lookup()
                        .enqueue_on_stream(
                            device,
                            self.stream,
                            &EmbeddingLookupLaunch::GatherEmbeddingRows(GatherEmbeddingRows {
                                embedding_rows: ws.block_input,
                                embedding_row_count: self.round.token_count,
                                column_count: dims.hidden_size,
                                token_ids: ws.metadata.readout_row_indices,
                                token_count: readout_count,
                                gathered_rows: ws.readout_hidden,
                            }),
                        )
                        .map_err(Qwen4CudaBackendError::EmbeddingLookupKernel)
                        .map(|()| ws.readout_hidden)
                };

                input_rows_res.and_then(|lm_head_input| {
                    let chunk_cap = self.capacity.logit_readout_row_capacity.get() as usize;
                    let total_rows = readout_count.get() as usize;
                    let hidden_row_bytes =
                        (dims.hidden_size.get() as usize).saturating_mul(size_of::<u16>());

                    (0..total_rows)
                        .step_by(chunk_cap)
                        .try_for_each(|row_offset| {
                            let chunk_rows_usize =
                                total_rows.saturating_sub(row_offset).min(chunk_cap);
                            u32::try_from(chunk_rows_usize)
                                .ok()
                                .and_then(NonZeroU32::new)
                                .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                                .and_then(|chunk_rows| {
                                    lm_head_input
                                        .sub_region(
                                            row_offset.saturating_mul(hidden_row_bytes),
                                            chunk_rows_usize.saturating_mul(hidden_row_bytes),
                                        )
                                        .map_err(Qwen4CudaBackendError::CudaDeviceRegion)
                                        .and_then(|input_chunk| {
                                            self.enqueue_logit_projection_chunk(
                                                input_chunk,
                                                chunk_rows,
                                                use_draft_nvfp4_lm_head,
                                            )
                                        })
                                        .and_then(|()| {
                                            self.enqueue_readout_reduction_chunk(
                                                row_offset, chunk_rows,
                                            )
                                        })
                                })
                        })
                })
            })
    }

    fn gather_selected_lm_head_weights(
        &self,
        selected_column_count: NonZeroU32,
    ) -> Result<(), Qwen4CudaBackendError> {
        let device = self.kernels.device();
        let ws = &self.pools.workspace;
        let dims = self.dimensions;
        match &self.weights.lm_head {
            LmHeadWeight::Uncompressed(lm_head_weight) => self
                .kernels
                .embedding_lookup()
                .enqueue_on_stream(
                    device,
                    self.stream,
                    &EmbeddingLookupLaunch::GatherEmbeddingRows(GatherEmbeddingRows {
                        embedding_rows: *lm_head_weight,
                        embedding_row_count: dims.vocabulary_size,
                        column_count: dims.hidden_size,
                        token_ids: ws.metadata.selected_logit_union_token_ids,
                        token_count: selected_column_count,
                        gathered_rows: ws.selected_lm_head_weight,
                    }),
                )
                .map_err(Qwen4CudaBackendError::EmbeddingLookupKernel),
            LmHeadWeight::Dfloat11Sliced(slices) => {
                let row_bytes = (dims.hidden_size.get() as usize).saturating_mul(size_of::<u16>());
                slices
                    .iter()
                    .filter(
                        |&&Dfloat11LmHeadSlice {
                             vocabulary_offset,
                             vocabulary_count,
                             ..
                         }| {
                            let slice_end =
                                vocabulary_offset.saturating_add(vocabulary_count.get());
                            self.round
                                .selected_logit_union_token_ids
                                .iter()
                                .any(|&tok| tok >= vocabulary_offset && tok < slice_end)
                        },
                    )
                    .try_for_each(
                        |&Dfloat11LmHeadSlice {
                             matrix,
                             vocabulary_offset,
                             vocabulary_count,
                         }| {
                            let slice_end =
                                vocabulary_offset.saturating_add(vocabulary_count.get());
                            self.materialize_static_bf16(StaticBf16Matrix::Dfloat11(matrix))
                                .and_then(|slice_region| {
                                    self.round
                                        .selected_logit_union_token_ids
                                        .iter()
                                        .enumerate()
                                        .filter(|&(_, &tok)| {
                                            tok >= vocabulary_offset && tok < slice_end
                                        })
                                        .try_for_each(|(dst_col, &tok)| {
                                            let local_row =
                                                tok.saturating_sub(vocabulary_offset) as usize;
                                            slice_region
                                                .sub_region(
                                                    local_row.saturating_mul(row_bytes),
                                                    row_bytes,
                                                )
                                                .and_then(|src| {
                                                    ws.selected_lm_head_weight
                                                        .sub_region(
                                                            dst_col.saturating_mul(row_bytes),
                                                            row_bytes,
                                                        )
                                                        .map(|dst| (src, dst))
                                                })
                                                .map_err(Qwen4CudaBackendError::CudaDeviceRegion)
                                                .and_then(|(src, dst)| {
                                                    self.stream
                                                        .copy_device_to_device_async(
                                                            device, &src, &dst,
                                                        )
                                                        .map_err(Qwen4CudaBackendError::CudaDriver)
                                                })
                                        })
                                })
                        },
                    )
            }
        }
    }

    fn gdn_input_regions(
        &self,
        gdn_layer_index: usize,
        qkv_width: NonZeroU32,
    ) -> Result<GdnInputRegions, Qwen4CudaBackendError> {
        let ws = &self.pools.workspace;
        if !self.round.defer_history_commit {
            return Ok(GdnInputRegions {
                qkv: ws.gdn_qkv,
                decay_a: ws.gdn_a,
                beta_b: ws.gdn_b,
            });
        }
        let max_tokens = self.pools.verify_token_capacity.get() as usize;
        let qkv_stride = max_tokens
            .saturating_mul(qkv_width.get() as usize)
            .saturating_mul(size_of::<u16>());
        let ab_stride = max_tokens
            .saturating_mul(self.dimensions.linear_attention_value_head_count.get() as usize)
            .saturating_mul(size_of::<u16>());
        ws.verify_gdn_conv_inputs
            .sub_region(gdn_layer_index.saturating_mul(qkv_stride), qkv_stride)
            .and_then(|qkv| {
                ws.verify_gdn_a
                    .sub_region(gdn_layer_index.saturating_mul(ab_stride), ab_stride)
                    .and_then(|decay_a| {
                        ws.verify_gdn_b
                            .sub_region(gdn_layer_index.saturating_mul(ab_stride), ab_stride)
                            .map(|beta_b| GdnInputRegions {
                                qkv,
                                decay_a,
                                beta_b,
                            })
                    })
            })
            .map_err(Qwen4CudaBackendError::CudaDeviceRegion)
    }

    fn materialize_static_bf16(
        &self,
        weight: StaticBf16Matrix,
    ) -> Result<CudaDeviceRegion, Qwen4CudaBackendError> {
        match weight {
            StaticBf16Matrix::Uncompressed(region) => Ok(region),
            StaticBf16Matrix::Dfloat11(Dfloat11DeviceMatrix {
                codebook_words,
                sign_mantissa,
                exponent_bitstream,
                block_bit_offsets,
                thread_bit_offsets,
                element_count,
                uncompressed_bytes,
            }) => self
                .pools
                .workspace
                .dfloat11_staging
                .sub_region(0, uncompressed_bytes)
                .map_err(Qwen4CudaBackendError::CudaDeviceRegion)
                .and_then(|staging| {
                    self.kernels
                        .dfloat11()
                        .enqueue_on_stream(
                            self.kernels.device(),
                            self.stream,
                            DecompressDfloat11Bf16 {
                                codebook_words,
                                sign_mantissa,
                                exponent_bitstream,
                                block_bit_offsets,
                                thread_bit_offsets,
                                element_count,
                                output_bf16: staging,
                            },
                            DependentLaunch::AtCompletion,
                        )
                        .map_err(Qwen4CudaBackendError::Dfloat11Kernel)
                        .map(|()| staging)
                }),
        }
    }

    fn qsa_index_qk_region(
        &self,
        verify_qsa_layer_index: Option<usize>,
    ) -> Result<CudaDeviceRegion, Qwen4CudaBackendError> {
        let ws = &self.pools.workspace;
        let Some(qsa_layer_index) =
            verify_qsa_layer_index.filter(|_| self.round.defer_history_commit)
        else {
            return Ok(ws.qsa_index_qk);
        };
        let qk_width = self.dimensions.qsa_indexer_qk_width() as usize;
        let max_tokens = self.pools.verify_token_capacity.get() as usize;
        let layer_stride_bytes = max_tokens
            .saturating_mul(qk_width)
            .saturating_mul(size_of::<u16>());
        ws.verify_qsa_index_qk
            .sub_region(
                qsa_layer_index.saturating_mul(layer_stride_bytes),
                layer_stride_bytes,
            )
            .map_err(Qwen4CudaBackendError::CudaDeviceRegion)
    }
}
