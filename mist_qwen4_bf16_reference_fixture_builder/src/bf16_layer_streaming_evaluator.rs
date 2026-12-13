use std::num::NonZeroU32;

use mist_backend_qwen4_cuda::qwen4_model_dimensions::Qwen4ModelDimensions;
use mist_cuda_dense_projection_kernels::dense_projection_launch::DenseProjectionLaunch;
use mist_cuda_dense_projection_kernels::linear_rows::LinearRows;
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
use mist_cuda_normalization_kernels::gated_rms_norm_rows::GatedRmsNormRows;
use mist_cuda_normalization_kernels::normalization_launch::NormalizationLaunch;
use mist_cuda_qwen4_hyper_connection_kernels::expand_hyper_streams::ExpandHyperStreams;
use mist_cuda_qwen4_hyper_connection_kernels::grouped_zero_centered_rms_norm_rows::GroupedZeroCenteredRmsNormRows;
use mist_cuda_qwen4_hyper_connection_kernels::hyper_mix_down_silu::HyperMixDownSilu;
use mist_cuda_qwen4_hyper_connection_kernels::hyper_stream_inject::HyperStreamInject;
use mist_cuda_qwen4_hyper_connection_kernels::hyper_stream_mix::HyperStreamMix;
use mist_cuda_qwen4_hyper_connection_kernels::qwen4_hyper_connection_launch::Qwen4HyperConnectionLaunch;
use mist_cuda_qwen4_moe_kernels::add_gated_shared_expert::AddGatedSharedExpert;
use mist_cuda_qwen4_moe_kernels::bf16_expert_linear_gathering_rows::Bf16ExpertLinearGatheringRows;
use mist_cuda_qwen4_moe_kernels::bf16_expert_linear_grouped_rows::Bf16ExpertLinearGroupedRows;
use mist_cuda_qwen4_moe_kernels::qwen4_moe_launch::Qwen4MoeLaunch;
use mist_cuda_qwen4_moe_kernels::route_tokens_with_shared_gate::RouteTokensWithSharedGate;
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
use mist_cuda_routed_experts_kernels::routed_experts_launch::RoutedExpertsLaunch;
use mist_cuda_swiglu_kernels::swiglu_launch::SwigluLaunch;
use mist_cuda_swiglu_kernels::swiglu_rows::SwigluRows;
use mist_qwen4_checkpoint_schema::qwen4_layer_kind::Qwen4LayerKind;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;

use crate::bf16_reference_fixture_error::Bf16ReferenceFixtureError;
use crate::streaming_layer_arenas::StreamingLayerArenas;
use crate::streaming_layer_arenas::TOKENS_PER_KV_PAGE;

struct BatchMetadata {
    token_count: NonZeroU32,
    sequence_count: NonZeroU32,
    kv_page_count: NonZeroU32,
    conv_chunk_count: NonZeroU32,
    delta_rule_chunk_count: NonZeroU32,
    token_ids: Vec<u32>,
    token_positions: Vec<u32>,
    token_page_table_offsets: Vec<u32>,
    page_tables: Vec<u32>,
    sequence_slots: Vec<u32>,
    sequence_token_starts: Vec<u32>,
    sequence_token_counts: Vec<u32>,
    sequence_past_lengths: Vec<u32>,
    sequence_page_table_offsets: Vec<u32>,
    conv_token_chunks: Vec<u32>,
    delta_rule_chunks: Vec<u32>,
    readout_row_indices: Vec<u32>,
}

impl BatchMetadata {
    fn from_sequences(sequences: &[Vec<u32>]) -> Result<Self, Bf16ReferenceFixtureError> {
        if sequences.is_empty() || sequences.iter().any(Vec::is_empty) {
            return Err(Bf16ReferenceFixtureError::InvalidInput {
                reason: "sequences must be non-empty",
            });
        }

        let mut token_ids = Vec::new();
        let mut token_positions = Vec::new();
        let mut token_page_table_offsets = Vec::new();
        let mut page_tables = Vec::new();
        let mut sequence_slots = Vec::new();
        let mut sequence_token_starts = Vec::new();
        let mut sequence_token_counts = Vec::new();
        let mut sequence_past_lengths = Vec::new();
        let mut sequence_page_table_offsets = Vec::new();
        let mut conv_token_chunks = Vec::new();
        let mut delta_rule_chunks = Vec::new();
        let mut readout_row_indices = Vec::new();
        let mut next_page = 0_u32;

        for (seq_idx, seq) in sequences.iter().enumerate() {
            let seq_u32 = u32::try_from(seq_idx).unwrap_or(0);
            let start = u32::try_from(token_ids.len()).unwrap_or(0);
            let count = u32::try_from(seq.len()).unwrap_or(0);
            let pages_needed = count.div_ceil(TOKENS_PER_KV_PAGE);
            let pt_offset = u32::try_from(page_tables.len()).unwrap_or(0);

            for _ in 0..pages_needed {
                page_tables.push(next_page);
                next_page = next_page.saturating_add(1);
            }
            sequence_slots.push(seq_u32);
            sequence_token_starts.push(start);
            sequence_token_counts.push(count);
            sequence_past_lengths.push(0);
            sequence_page_table_offsets.push(pt_offset);
            readout_row_indices.push(start.saturating_add(count.saturating_sub(1)));

            for (pos, &tok) in seq.iter().enumerate() {
                token_ids.push(tok);
                token_positions.push(u32::try_from(pos).unwrap_or(0));
                token_page_table_offsets.push(pt_offset);
            }
            for chunk in CausalConvolveChannels::token_chunks_of_segment(seq_u32, count) {
                conv_token_chunks.extend_from_slice(&chunk.to_device_words());
            }
            for chunk in NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients::chunks_of_segment(
                seq_u32, 0, count,
            ) {
                delta_rule_chunks.extend_from_slice(&chunk.to_device_words());
            }
        }

        Ok(Self {
            token_count: NonZeroU32::new(u32::try_from(token_ids.len()).unwrap_or(0)).ok_or(
                Bf16ReferenceFixtureError::InvalidInput {
                    reason: "zero tokens",
                },
            )?,
            sequence_count: NonZeroU32::new(u32::try_from(sequences.len()).unwrap_or(0)).ok_or(
                Bf16ReferenceFixtureError::InvalidInput {
                    reason: "zero sequences",
                },
            )?,
            kv_page_count: NonZeroU32::new(next_page).ok_or(
                Bf16ReferenceFixtureError::InvalidInput {
                    reason: "zero KV pages",
                },
            )?,
            conv_chunk_count: NonZeroU32::new(
                u32::try_from(conv_token_chunks.len() / 2).unwrap_or(0),
            )
            .ok_or(Bf16ReferenceFixtureError::InvalidInput {
                reason: "zero conv chunks",
            })?,
            delta_rule_chunk_count: NonZeroU32::new(
                u32::try_from(delta_rule_chunks.len() / 2).unwrap_or(0),
            )
            .ok_or(Bf16ReferenceFixtureError::InvalidInput {
                reason: "zero delta-rule chunks",
            })?,
            token_ids,
            token_positions,
            token_page_table_offsets,
            page_tables,
            sequence_slots,
            sequence_token_starts,
            sequence_token_counts,
            sequence_past_lengths,
            sequence_page_table_offsets,
            conv_token_chunks,
            delta_rule_chunks,
            readout_row_indices,
        })
    }
}

struct StreamingPass<'pass> {
    kernels: &'pass KernelFamilies,
    checkpoint: &'pass ValidatedSafetensorsCheckpoint,
    dims: &'pass Qwen4ModelDimensions,
    stream: &'pass CudaStream,
    arenas: &'pass StreamingLayerArenas,
    meta: &'pass BatchMetadata,
}

impl StreamingPass<'_> {
    fn enqueue_linear(&self, rows: LinearRows) -> Result<(), Bf16ReferenceFixtureError> {
        self.kernels
            .dense_projection()
            .enqueue_on_stream(
                self.kernels.device(),
                self.stream,
                &DenseProjectionLaunch::LinearRows(rows),
            )
            .map_err(Bf16ReferenceFixtureError::DenseProjectionKernel)
    }

    fn run_all_layers(
        &self,
        sequences: &[Vec<u32>],
    ) -> Result<Vec<Vec<f32>>, Bf16ReferenceFixtureError> {
        let device = self.kernels.device();
        self.upload_batch_metadata()?;
        self.run_embedding_and_expand()?;

        for layer_idx in 0..self.dims.layer_count.get() {
            let prefix = format!("model.language_model.layers.{layer_idx}");
            if layer_idx == self.dims.ple_layer_index {
                self.run_ple_sublayer(sequences, &prefix)?;
            }
            self.run_hc_mix(&format!("{prefix}.attn_hyper_connection"))?;
            match Qwen4LayerKind::at_layer_index(layer_idx as usize) {
                Qwen4LayerKind::LinearAttention => self.run_gdn_sublayer(&prefix)?,
                Qwen4LayerKind::SparseFullAttention => self.run_qsa_sublayer(&prefix)?,
            }
            self.run_hc_inject(&format!("{prefix}.attn_hyper_connection"))?;
            self.run_hc_mix(&format!("{prefix}.mlp_hyper_connection"))?;
            self.run_moe_sublayer(&prefix)?;
            self.run_hc_inject(&format!("{prefix}.mlp_hyper_connection"))?;
            self.stream
                .synchronize(device)
                .map_err(Bf16ReferenceFixtureError::CudaDriver)?;
        }

        self.run_readout_logits()
    }

    fn run_embedding_and_expand(&self) -> Result<(), Bf16ReferenceFixtureError> {
        let device = self.kernels.device();
        let dims = self.dims;
        let arenas = self.arenas;
        StreamingLayerArenas::upload_tensor_bytes(
            device,
            self.checkpoint,
            "model.language_model.embed_tokens.weight",
            &arenas.weights.vocab_matrix,
        )?;
        self.kernels
            .embedding_lookup()
            .enqueue_on_stream(
                device,
                self.stream,
                &EmbeddingLookupLaunch::GatherEmbeddingRows(GatherEmbeddingRows {
                    embedding_rows: arenas.weights.vocab_matrix,
                    embedding_row_count: dims.vocabulary_size,
                    column_count: dims.hidden_size,
                    token_ids: arenas.state.token_ids,
                    token_count: self.meta.token_count,
                    gathered_rows: arenas.ws.embedded_rows,
                }),
            )
            .map_err(Bf16ReferenceFixtureError::EmbeddingLookupKernel)?;
        self.kernels
            .qwen4_hyper_connection()
            .launch_on_stream(
                device,
                self.stream,
                &Qwen4HyperConnectionLaunch::ExpandHyperStreams(ExpandHyperStreams {
                    input_rows: arenas.ws.embedded_rows,
                    token_count: self.meta.token_count,
                    hidden_size: dims.hidden_size,
                    stream_count: dims.hyper_connection_stream_count,
                    output_rows: arenas.ws.hyper_states,
                }),
                DependentLaunch::AtCompletion,
            )
            .map_err(Bf16ReferenceFixtureError::HyperConnectionKernel)?;
        self.stream
            .synchronize(device)
            .map_err(Bf16ReferenceFixtureError::CudaDriver)
    }

    fn run_gdn_derive_inputs(
        &self,
        sequences: SlottedSequences,
        delta_rule_states: DeltaRuleStates,
        chunk_coefficients: DeltaRuleChunkCoefficients,
    ) -> Result<(), Bf16ReferenceFixtureError> {
        let device = self.kernels.device();
        let dims = self.dims;
        let arenas = self.arenas;
        let meta = self.meta;
        let qkv_w = NonZeroU32::new(dims.gdn_qkv_width()).unwrap_or(NonZeroU32::MIN);
        self.kernels
            .gated_delta_rule()
            .enqueue_delta_rule_inputs_on_stream(
                device,
                self.stream,
                &DeriveDeltaRuleInputs {
                    convolution_and_token_gates: ConvolveChannelsAndDeriveTokenGates {
                        convolution: CausalConvolveChannels {
                            inputs: arenas.ws.gdn_qkv,
                            channel_kernels: arenas.weights.gdn_conv1d_f32,
                            token_count: meta.token_count,
                            sequences,
                            token_chunks: SegmentChunks {
                                chunks: arenas.state.conv_token_chunks,
                                chunk_count: meta.conv_chunk_count,
                            },
                            states: ConvolutionStates {
                                fragments: RecurrentStateFragments {
                                    addresses: arenas.state.gdn_fragment_addresses,
                                    sequence_slot_count: meta.sequence_count,
                                    fragments_per_sequence_slot: arenas
                                        .state
                                        .gdn_fragments_per_slot,
                                    first_fragment: 0,
                                },
                                channel_count: qkv_w,
                                kernel_size: dims.linear_attention_conv_kernel_size,
                            },
                            mid_segment_snapshot_saves: arenas.state.empty_mid_segment_saves,
                            outputs: arenas.ws.gdn_convolved,
                            defer_state_update: false,
                        },
                        token_gates: DeriveDeltaRuleTokenGates {
                            gate_inputs: DeltaRuleTokenGateInputs {
                                decay_inputs: TokenRowColumns {
                                    rows: arenas.ws.gdn_a,
                                    row_column_count: dims.linear_attention_value_head_count,
                                    first_column: 0,
                                },
                                beta_inputs: TokenRowColumns {
                                    rows: arenas.ws.gdn_b,
                                    row_column_count: dims.linear_attention_value_head_count,
                                    first_column: 0,
                                },
                            },
                            decay_parameters: DeltaRuleDecayParameters {
                                decay_rates: arenas.weights.gdn_decay_rates_f64,
                                dt_biases: arenas.weights.gdn_dt_biases_f64,
                            },
                            token_count: meta.token_count,
                            value_head_count: dims.linear_attention_value_head_count,
                            token_gates: arenas.ws.gdn_token_gates,
                        },
                    },
                    head_normalization_and_chunk_coefficients:
                        NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients {
                            query_columns: TokenRowColumns {
                                rows: arenas.ws.gdn_convolved,
                                row_column_count: qkv_w,
                                first_column: 0,
                            },
                            first_key_column: dims.gdn_key_width(),
                            token_gates: arenas.ws.gdn_token_gates,
                            token_positions: arenas.state.token_positions,
                            token_count: meta.token_count,
                            sequences,
                            chunks: SegmentChunks {
                                chunks: arenas.state.delta_rule_chunks,
                                chunk_count: meta.delta_rule_chunk_count,
                            },
                            states: delta_rule_states,
                            normalization: DeltaRuleHeadNormalization {
                                epsilon: f64::from(dims.rms_norm_epsilon),
                                query_scale: 1.0
                                    / f64::from(dims.linear_attention_key_head_dim.get()).sqrt(),
                            },
                            normalized_queries: arenas.ws.gdn_norm_q,
                            normalized_keys: arenas.ws.gdn_norm_k,
                            chunk_coefficients,
                            defer_state_update: false,
                        },
                },
            )
            .map_err(Bf16ReferenceFixtureError::GatedDeltaRuleKernel)
    }

    fn run_gdn_projections(&self) -> Result<(), Bf16ReferenceFixtureError> {
        let dims = self.dims;
        let arenas = self.arenas;
        let qkv_w = NonZeroU32::new(dims.gdn_qkv_width()).unwrap_or(NonZeroU32::MIN);
        let val_w = NonZeroU32::new(dims.gdn_value_width()).unwrap_or(NonZeroU32::MIN);

        self.enqueue_linear(LinearRows {
            input_rows: arenas.ws.block_input,
            weight: arenas.weights.gdn_in_proj_qkv,
            row_count: self.meta.token_count,
            input_column_count: dims.hidden_size,
            output_column_count: qkv_w,
            output_rows: arenas.ws.gdn_qkv,
        })?;
        self.enqueue_linear(LinearRows {
            input_rows: arenas.ws.block_input,
            weight: arenas.weights.gdn_in_proj_z,
            row_count: self.meta.token_count,
            input_column_count: dims.hidden_size,
            output_column_count: val_w,
            output_rows: arenas.ws.gdn_z,
        })?;
        self.enqueue_linear(LinearRows {
            input_rows: arenas.ws.block_input,
            weight: arenas.weights.gdn_in_proj_a,
            row_count: self.meta.token_count,
            input_column_count: dims.hidden_size,
            output_column_count: dims.linear_attention_value_head_count,
            output_rows: arenas.ws.gdn_a,
        })?;
        self.enqueue_linear(LinearRows {
            input_rows: arenas.ws.block_input,
            weight: arenas.weights.gdn_in_proj_b,
            row_count: self.meta.token_count,
            input_column_count: dims.hidden_size,
            output_column_count: dims.linear_attention_value_head_count,
            output_rows: arenas.ws.gdn_b,
        })
    }

    fn run_gdn_sublayer(&self, layer_prefix: &str) -> Result<(), Bf16ReferenceFixtureError> {
        let device = self.kernels.device();
        let dims = self.dims;
        let arenas = self.arenas;
        let meta = self.meta;
        let qkv_w = NonZeroU32::new(dims.gdn_qkv_width()).unwrap_or(NonZeroU32::MIN);
        let val_w = NonZeroU32::new(dims.gdn_value_width()).unwrap_or(NonZeroU32::MIN);

        self.upload_gdn_weights(layer_prefix)?;

        let sequences = SlottedSequences {
            token_starts: arenas.state.sequence_token_starts,
            token_counts: arenas.state.sequence_token_counts,
            sequence_slots: arenas.state.sequence_slots,
            sequence_count: meta.sequence_count,
        };
        let delta_rule_states = DeltaRuleStates {
            fragments: RecurrentStateFragments {
                addresses: arenas.state.gdn_fragment_addresses,
                sequence_slot_count: meta.sequence_count,
                fragments_per_sequence_slot: arenas.state.gdn_fragments_per_slot,
                first_fragment: arenas.state.gdn_first_value_head,
            },
            first_open_chunk_rows_fragment: arenas.state.gdn_first_open_chunk_rows,
            first_open_chunk_keys_fragment: arenas.state.gdn_first_open_chunk_keys,
            value_head_count: dims.linear_attention_value_head_count,
            query_key_head_count: dims.linear_attention_key_head_count,
            key_dimension: dims.linear_attention_key_head_dim,
            value_dimension: dims.linear_attention_value_head_dim,
        };
        let chunk_coefficients = DeltaRuleChunkCoefficients {
            residual_weights: arenas.ws.gdn_residual_weights,
            query_coefficients: arenas.ws.gdn_query_coefficients,
            decays_to_chunk_end: arenas.ws.gdn_decays_to_chunk_end,
            decays_since_chunk_start: arenas.ws.gdn_decays_since_chunk_start,
        };

        self.run_gdn_projections()?;
        self.run_gdn_derive_inputs(sequences, delta_rule_states, chunk_coefficients)?;

        self.kernels
            .gated_delta_rule()
            .enqueue_on_stream(
                device,
                self.stream,
                &GatedDeltaRuleLaunch::GatedDeltaRuleHeads(GatedDeltaRuleHeads {
                    token_inputs: DeltaRuleTokenInputs {
                        queries: arenas.ws.gdn_norm_q,
                        keys: arenas.ws.gdn_norm_k,
                        values: TokenRowColumns {
                            rows: arenas.ws.gdn_convolved,
                            row_column_count: qkv_w,
                            first_column: dims.gdn_key_width().saturating_mul(2),
                        },
                        token_gates: arenas.ws.gdn_token_gates,
                        token_positions: arenas.state.token_positions,
                        token_count: meta.token_count,
                    },
                    chunk_coefficients,
                    sequences,
                    states: delta_rule_states,
                    mid_segment_snapshot_saves: arenas.state.empty_mid_segment_saves,
                    outputs: arenas.ws.gdn_heads_out,
                    defer_state_update: false,
                }),
            )
            .map_err(Bf16ReferenceFixtureError::GatedDeltaRuleKernel)?;

        self.kernels
            .normalization()
            .enqueue_on_stream(
                device,
                self.stream,
                &NormalizationLaunch::GatedRmsNorm(GatedRmsNormRows {
                    input_rows: arenas.ws.gdn_heads_out,
                    gate_rows: arenas.ws.gdn_z,
                    scale: arenas.weights.gdn_norm_f32,
                    epsilon: f64::from(dims.rms_norm_epsilon),
                    token_count: meta.token_count,
                    heads_per_token: dims.linear_attention_value_head_count,
                    column_count: dims.linear_attention_value_head_dim,
                    output_rows: arenas.ws.gdn_gated_out,
                }),
                DependentLaunch::AtCompletion,
            )
            .map_err(Bf16ReferenceFixtureError::NormalizationKernel)?;

        self.enqueue_linear(LinearRows {
            input_rows: arenas.ws.gdn_gated_out,
            weight: arenas.weights.gdn_out_proj,
            row_count: meta.token_count,
            input_column_count: val_w,
            output_column_count: dims.hidden_size,
            output_rows: arenas.ws.block_output,
        })
    }

    fn run_grouped_rms_norm(
        &self,
        input_rows: CudaDeviceRegion,
        weight: CudaDeviceRegion,
        output_rows: CudaDeviceRegion,
    ) -> Result<(), Bf16ReferenceFixtureError> {
        self.kernels
            .qwen4_hyper_connection()
            .launch_on_stream(
                self.kernels.device(),
                self.stream,
                &Qwen4HyperConnectionLaunch::GroupedZeroCenteredRmsNormRows(
                    GroupedZeroCenteredRmsNormRows {
                        input_rows,
                        unit_offset_weight: weight,
                        epsilon: f64::from(self.dims.rms_norm_epsilon),
                        token_count: self.meta.token_count,
                        group_count: self.dims.hyper_connection_stream_count,
                        group_size: self.dims.hidden_size,
                        output_rows,
                    },
                ),
                DependentLaunch::AtCompletion,
            )
            .map_err(Bf16ReferenceFixtureError::HyperConnectionKernel)
    }

    fn run_hc_inject(&self, prefix: &str) -> Result<(), Bf16ReferenceFixtureError> {
        let device = self.kernels.device();
        let dims = self.dims;
        let arenas = self.arenas;

        StreamingLayerArenas::upload_tensor_bytes(
            device,
            self.checkpoint,
            &format!("{prefix}.block_inject_weight.weight"),
            &arenas.weights.hc_inject,
        )?;
        self.kernels
            .qwen4_hyper_connection()
            .launch_on_stream(
                device,
                self.stream,
                &Qwen4HyperConnectionLaunch::HyperStreamInject(HyperStreamInject {
                    input_streams: arenas.ws.hyper_states,
                    normed_streams: arenas.ws.hyper_normed,
                    block_inject_weight: arenas.weights.hc_inject,
                    block_output: arenas.ws.block_output,
                    token_count: self.meta.token_count,
                    stream_count: dims.hyper_connection_stream_count,
                    hidden_size: dims.hidden_size,
                    output_streams: arenas.ws.hyper_states,
                }),
                DependentLaunch::AtCompletion,
            )
            .map_err(Bf16ReferenceFixtureError::HyperConnectionKernel)
    }

    fn run_hc_mix(&self, prefix: &str) -> Result<(), Bf16ReferenceFixtureError> {
        let device = self.kernels.device();
        let dims = self.dims;
        let arenas = self.arenas;
        let hc_w = NonZeroU32::new(dims.hyper_width()).unwrap_or(NonZeroU32::MIN);
        let stream_count_u16 = u16::try_from(dims.hyper_connection_stream_count.get()).unwrap_or(4);

        StreamingLayerArenas::upload_tensor_bytes(
            device,
            self.checkpoint,
            &format!("{prefix}.hc_norm.weight"),
            &arenas.weights.hc_norm,
        )?;
        StreamingLayerArenas::upload_tensor_bytes(
            device,
            self.checkpoint,
            &format!("{prefix}.input_mix_weight_down.weight"),
            &arenas.weights.hc_down,
        )?;
        StreamingLayerArenas::upload_tensor_bytes(
            device,
            self.checkpoint,
            &format!("{prefix}.input_mix_weight_up.weight"),
            &arenas.weights.hc_up,
        )?;

        self.run_grouped_rms_norm(
            arenas.ws.hyper_states,
            arenas.weights.hc_norm,
            arenas.ws.hyper_normed,
        )?;
        self.kernels
            .qwen4_hyper_connection()
            .launch_on_stream(
                device,
                self.stream,
                &Qwen4HyperConnectionLaunch::HyperMixDownSilu(HyperMixDownSilu {
                    normed_streams: arenas.ws.hyper_normed,
                    mix_down_weight: arenas.weights.hc_down,
                    pre_silu_scale: 1.0_f32 / f32::from(stream_count_u16),
                    flattened_stream_width: hc_w,
                    low_rank: dims.hyper_connection_low_rank,
                    token_count: self.meta.token_count,
                    low_rank_output: arenas.ws.ws_hc_silu,
                }),
                DependentLaunch::AtCompletion,
            )
            .map_err(Bf16ReferenceFixtureError::HyperConnectionKernel)?;
        self.kernels
            .qwen4_hyper_connection()
            .launch_on_stream(
                device,
                self.stream,
                &Qwen4HyperConnectionLaunch::HyperStreamMix(HyperStreamMix {
                    low_rank_rows: arenas.ws.ws_hc_silu,
                    mix_up_weight: arenas.weights.hc_up,
                    normed_streams: arenas.ws.hyper_normed,
                    token_count: self.meta.token_count,
                    stream_count: dims.hyper_connection_stream_count,
                    hidden_size: dims.hidden_size,
                    low_rank: dims.hyper_connection_low_rank,
                    mixed_output: arenas.ws.block_input,
                }),
                DependentLaunch::AtCompletion,
            )
            .map_err(Bf16ReferenceFixtureError::HyperConnectionKernel)
    }

    fn run_moe_routed_down_and_combine(
        &self,
        routing: ExpertRouting,
        expert_tiles: ExpertTiles,
        assignments: NonZeroU32,
    ) -> Result<(), Bf16ReferenceFixtureError> {
        let device = self.kernels.device();
        let dims = self.dims;
        let arenas = self.arenas;
        self.kernels
            .qwen4_moe()
            .launch_on_stream(
                device,
                self.stream,
                &Qwen4MoeLaunch::Bf16ExpertLinearGroupedRows(Bf16ExpertLinearGroupedRows {
                    grouped_input_rows: arenas.ws.ws_moe_routed_swiglu,
                    expert_weights: arenas.weights.moe_experts_down_proj,
                    routing,
                    expert_tiles,
                    assignment_count: assignments,
                    input_column_count: dims.routed_expert_intermediate_size,
                    output_column_count: dims.hidden_size,
                    output_rows: arenas.ws.ws_moe_routed_down,
                }),
                DependentLaunch::AtCompletion,
            )
            .map_err(Bf16ReferenceFixtureError::MoeKernel)?;
        self.kernels
            .routed_experts()
            .enqueue_on_stream(
                device,
                self.stream,
                &RoutedExpertsLaunch::CombineExpertOutputs(CombineExpertOutputs {
                    token_expert_routing_weights: arenas.ws.ws_moe_routing_weights,
                    assignment_grouped_row_indices: arenas.ws.ws_moe_assignment_grouped_row_indices,
                    expert_output_rows: arenas.ws.ws_moe_routed_down,
                    experts_per_token: dims.active_expert_count,
                    column_count: dims.hidden_size,
                    token_count: self.meta.token_count,
                    output_rows: arenas.ws.ws_moe_routed_combined,
                }),
            )
            .map_err(Bf16ReferenceFixtureError::RoutedExpertsKernel)
    }

    fn run_moe_routed_experts(&self) -> Result<(), Bf16ReferenceFixtureError> {
        let device = self.kernels.device();
        let dims = self.dims;
        let arenas = self.arenas;
        let routing = ExpertRouting {
            expert_count: dims.routed_expert_count,
            experts_per_token: dims.active_expert_count,
        };
        let expert_tiles = ExpertTiles {
            experts: arenas.ws.ws_moe_tile_experts,
            first_rows: arenas.ws.ws_moe_tile_first_rows,
            row_counts: arenas.ws.ws_moe_tile_row_counts,
            count: arenas.ws.ws_moe_tile_count,
        };
        let assignments = self
            .meta
            .token_count
            .checked_mul(dims.active_expert_count)
            .unwrap_or(NonZeroU32::MIN);
        let two_inter =
            NonZeroU32::new(dims.routed_expert_intermediate_size.get().saturating_mul(2))
                .unwrap_or(NonZeroU32::MIN);

        self.kernels
            .routed_experts()
            .enqueue_on_stream(
                device,
                self.stream,
                &RoutedExpertsLaunch::GroupExpertAssignments(GroupExpertAssignments {
                    token_experts: arenas.ws.ws_moe_token_experts,
                    routing,
                    token_count: self.meta.token_count,
                    grouped_row_token_indices: arenas.ws.ws_moe_grouped_row_token_indices,
                    assignment_grouped_row_indices: arenas.ws.ws_moe_assignment_grouped_row_indices,
                    block_histograms: arenas.ws.ws_moe_block_histograms,
                    expert_tiles,
                }),
            )
            .map_err(Bf16ReferenceFixtureError::RoutedExpertsKernel)?;
        self.kernels
            .qwen4_moe()
            .launch_on_stream(
                device,
                self.stream,
                &Qwen4MoeLaunch::Bf16ExpertLinearGatheringRows(Bf16ExpertLinearGatheringRows {
                    token_input_rows: arenas.ws.block_input,
                    grouped_row_token_indices: arenas.ws.ws_moe_grouped_row_token_indices,
                    expert_weights: arenas.weights.moe_experts_gate_up_proj,
                    routing,
                    expert_tiles,
                    token_count: self.meta.token_count,
                    assignment_count: assignments,
                    input_column_count: dims.hidden_size,
                    output_column_count: two_inter,
                    output_rows: arenas.ws.ws_moe_routed_gate_up,
                }),
                DependentLaunch::AtCompletion,
            )
            .map_err(Bf16ReferenceFixtureError::MoeKernel)?;
        self.kernels
            .swiglu()
            .enqueue_on_stream(
                device,
                self.stream,
                &SwigluLaunch::SwigluRows(SwigluRows {
                    gate: TokenRowColumns {
                        rows: arenas.ws.ws_moe_routed_gate_up,
                        row_column_count: two_inter,
                        first_column: 0,
                    },
                    up: TokenRowColumns {
                        rows: arenas.ws.ws_moe_routed_gate_up,
                        row_column_count: two_inter,
                        first_column: dims.routed_expert_intermediate_size.get(),
                    },
                    token_count: assignments,
                    column_count: dims.routed_expert_intermediate_size,
                    output_rows: arenas.ws.ws_moe_routed_swiglu,
                }),
                DependentLaunch::AtCompletion,
            )
            .map_err(Bf16ReferenceFixtureError::SwigluKernel)?;
        self.run_moe_routed_down_and_combine(routing, expert_tiles, assignments)
    }

    fn run_moe_shared_expert(&self) -> Result<(), Bf16ReferenceFixtureError> {
        let device = self.kernels.device();
        let dims = self.dims;
        let arenas = self.arenas;
        self.enqueue_linear(LinearRows {
            input_rows: arenas.ws.block_input,
            weight: arenas.weights.moe_shared_gate_proj,
            row_count: self.meta.token_count,
            input_column_count: dims.hidden_size,
            output_column_count: dims.shared_expert_intermediate_size,
            output_rows: arenas.ws.ws_moe_shared_gate,
        })?;
        self.enqueue_linear(LinearRows {
            input_rows: arenas.ws.block_input,
            weight: arenas.weights.moe_shared_up_proj,
            row_count: self.meta.token_count,
            input_column_count: dims.hidden_size,
            output_column_count: dims.shared_expert_intermediate_size,
            output_rows: arenas.ws.ws_moe_shared_up,
        })?;
        self.kernels
            .swiglu()
            .enqueue_on_stream(
                device,
                self.stream,
                &SwigluLaunch::SwigluRows(SwigluRows {
                    gate: TokenRowColumns {
                        rows: arenas.ws.ws_moe_shared_gate,
                        row_column_count: dims.shared_expert_intermediate_size,
                        first_column: 0,
                    },
                    up: TokenRowColumns {
                        rows: arenas.ws.ws_moe_shared_up,
                        row_column_count: dims.shared_expert_intermediate_size,
                        first_column: 0,
                    },
                    token_count: self.meta.token_count,
                    column_count: dims.shared_expert_intermediate_size,
                    output_rows: arenas.ws.ws_moe_shared_swiglu,
                }),
                DependentLaunch::AtCompletion,
            )
            .map_err(Bf16ReferenceFixtureError::SwigluKernel)?;
        self.enqueue_linear(LinearRows {
            input_rows: arenas.ws.ws_moe_shared_swiglu,
            weight: arenas.weights.moe_shared_down_proj,
            row_count: self.meta.token_count,
            input_column_count: dims.shared_expert_intermediate_size,
            output_column_count: dims.hidden_size,
            output_rows: arenas.ws.ws_moe_shared_out,
        })?;
        self.kernels
            .qwen4_moe()
            .launch_on_stream(
                device,
                self.stream,
                &Qwen4MoeLaunch::AddGatedSharedExpert(AddGatedSharedExpert {
                    routed_output: arenas.ws.ws_moe_routed_combined,
                    shared_output: arenas.ws.ws_moe_shared_out,
                    shared_expert_gate_scales: arenas.ws.ws_moe_shared_gate_scales,
                    token_count: self.meta.token_count,
                    hidden_size: dims.hidden_size,
                    combined_output: arenas.ws.block_output,
                }),
                DependentLaunch::AtCompletion,
            )
            .map_err(Bf16ReferenceFixtureError::MoeKernel)
    }

    fn run_moe_sublayer(&self, layer_prefix: &str) -> Result<(), Bf16ReferenceFixtureError> {
        let device = self.kernels.device();
        let dims = self.dims;
        let arenas = self.arenas;
        self.upload_moe_weights(layer_prefix)?;
        self.kernels
            .dense_projection()
            .enqueue_on_stream(
                device,
                self.stream,
                &DenseProjectionLaunch::RouterLogitRows(LinearRows {
                    input_rows: arenas.ws.block_input,
                    weight: arenas.weights.moe_router_gate,
                    row_count: self.meta.token_count,
                    input_column_count: dims.hidden_size,
                    output_column_count: dims.routed_expert_count,
                    output_rows: arenas.ws.ws_moe_router_logits,
                }),
            )
            .map_err(Bf16ReferenceFixtureError::DenseProjectionKernel)?;
        self.kernels
            .qwen4_moe()
            .launch_on_stream(
                device,
                self.stream,
                &Qwen4MoeLaunch::RouteTokensWithSharedGate(RouteTokensWithSharedGate {
                    router_logits: arenas.ws.ws_moe_router_logits,
                    token_input_rows: arenas.ws.block_input,
                    shared_expert_gate_weight: arenas.weights.moe_shared_expert_gate,
                    hidden_size: dims.hidden_size,
                    expert_count: dims.routed_expert_count,
                    experts_per_token: dims.active_expert_count,
                    token_count: self.meta.token_count,
                    token_experts: arenas.ws.ws_moe_token_experts,
                    token_expert_routing_weights: arenas.ws.ws_moe_routing_weights,
                    shared_expert_gate_scales: arenas.ws.ws_moe_shared_gate_scales,
                }),
                DependentLaunch::AtCompletion,
            )
            .map_err(Bf16ReferenceFixtureError::MoeKernel)?;
        self.run_moe_routed_experts()?;
        self.run_moe_shared_expert()
    }

    fn run_ple_sublayer(
        &self,
        sequences: &[Vec<u32>],
        layer_prefix: &str,
    ) -> Result<(), Bf16ReferenceFixtureError> {
        let device = self.kernels.device();
        let dims = self.dims;
        let arenas = self.arenas;
        let hc_w = NonZeroU32::new(dims.hyper_width()).unwrap_or(NonZeroU32::MIN);
        self.upload_ple_weights(sequences, layer_prefix)?;
        self.enqueue_linear(LinearRows {
            input_rows: arenas.ws.ple_embeddings,
            weight: arenas.weights.ple_key_proj,
            row_count: self.meta.token_count,
            input_column_count: dims.ple_embedding_dim,
            output_column_count: hc_w,
            output_rows: arenas.ws.ple_keys,
        })?;
        self.enqueue_linear(LinearRows {
            input_rows: arenas.ws.ple_embeddings,
            weight: arenas.weights.ple_value_proj,
            row_count: self.meta.token_count,
            input_column_count: dims.ple_embedding_dim,
            output_column_count: dims.hidden_size,
            output_rows: arenas.ws.ple_values,
        })?;
        self.run_grouped_rms_norm(
            arenas.ws.ple_keys,
            arenas.weights.ple_norm_key,
            arenas.ws.ple_keys_normed,
        )?;
        self.run_grouped_rms_norm(
            arenas.ws.hyper_states,
            arenas.weights.ple_norm_query,
            arenas.ws.ple_queries_normed,
        )?;
        self.kernels
            .qwen4_ple()
            .launch_on_stream(
                device,
                self.stream,
                &Qwen4PleLaunch::SignedSqrtGate(SignedSqrtGate {
                    normed_keys: arenas.ws.ple_keys_normed,
                    normed_queries: arenas.ws.ple_queries_normed,
                    value_rows: arenas.ws.ple_values,
                    token_count: self.meta.token_count,
                    stream_count: dims.hyper_connection_stream_count,
                    hidden_size: dims.hidden_size,
                    gated_value_output: arenas.ws.ple_gated_values,
                }),
                DependentLaunch::AtCompletion,
            )
            .map_err(Bf16ReferenceFixtureError::PleKernel)?;
        self.run_grouped_rms_norm(
            arenas.ws.ple_gated_values,
            arenas.weights.ple_norm_conv,
            arenas.ws.ple_conv_input,
        )?;
        self.kernels
            .qwen4_ple()
            .launch_on_stream(
                device,
                self.stream,
                &Qwen4PleLaunch::DilatedConv1dSiluAdd(DilatedConv1dSiluAdd {
                    conv_input: arenas.ws.ple_conv_input,
                    gated_value: arenas.ws.ple_gated_values,
                    conv_weight: arenas.weights.ple_conv1d,
                    conv_states: arenas.state.ple_conv_states,
                    sequence_slots: arenas.state.sequence_slots,
                    sequence_token_starts: arenas.state.sequence_token_starts,
                    sequence_token_counts: arenas.state.sequence_token_counts,
                    channel_count: hc_w,
                    kernel_size: dims.ple_conv_kernel_size,
                    dilation: dims.ple_conv_dilation,
                    slot_count: self.meta.sequence_count,
                    sequence_count: self.meta.sequence_count,
                    total_token_count: self.meta.token_count,
                    residual_hidden_states: arenas.ws.hyper_states,
                    defer_state_update: false,
                }),
                DependentLaunch::AtCompletion,
            )
            .map_err(Bf16ReferenceFixtureError::PleKernel)
    }

    fn run_qsa_compress_and_select(
        &self,
        key_blocks_per_page: NonZeroU32,
    ) -> Result<(), Bf16ReferenceFixtureError> {
        let device = self.kernels.device();
        let dims = self.dims;
        let arenas = self.arenas;
        let meta = self.meta;
        self.kernels
            .qwen4_sparse_attention()
            .launch_on_stream(
                device,
                self.stream,
                &Qwen4SparseAttentionLaunch::CompressIndexKeys(CompressIndexKeys {
                    index_qk_rows: arenas.ws.qsa_index_qk,
                    key_norm_weight: arenas.weights.qsa_indexer_k_norm,
                    rotary_inv_freq: arenas.weights.rotary_inv_freq_f32,
                    epsilon: f64::from(dims.rms_norm_epsilon),
                    compression_tail_states: arenas.state.qsa_tail_states,
                    compressed_key_pages: arenas.state.qsa_compressed_key_pages,
                    page_tables: arenas.state.page_tables,
                    sequence_slots: arenas.state.sequence_slots,
                    sequence_page_table_offsets: arenas.state.sequence_page_table_offsets,
                    sequence_token_starts: arenas.state.sequence_token_starts,
                    sequence_token_counts: arenas.state.sequence_token_counts,
                    sequence_past_lengths: arenas.state.sequence_past_lengths,
                    indexer_query_head_count: dims.indexer_query_head_count,
                    indexer_head_dim: dims.indexer_head_dim,
                    rotary_dim: dims.full_attention_rotary_dim,
                    compress_ratio: dims.indexer_compress_ratio,
                    key_blocks_per_page,
                    compressed_key_page_stride_elements: NonZeroU32::new(
                        key_blocks_per_page
                            .get()
                            .saturating_mul(dims.indexer_head_dim.get()),
                    )
                    .unwrap_or(NonZeroU32::MIN),
                    page_count: arenas.state.kv_page_count,
                    slot_count: meta.sequence_count,
                    sequence_count: meta.sequence_count,
                    total_token_count: meta.token_count,
                    defer_tail_update: false,
                    kv_position_offset: 0,
                }),
                DependentLaunch::AtCompletion,
            )
            .map_err(Bf16ReferenceFixtureError::SparseAttentionKernel)?;
        self.kernels
            .qwen4_sparse_attention()
            .launch_on_stream(
                device,
                self.stream,
                &Qwen4SparseAttentionLaunch::ScoreAndSelectKeyBlocks(ScoreAndSelectKeyBlocks {
                    prepared_indexer_queries: arenas.ws.qsa_index_q,
                    compressed_key_pages: arenas.state.qsa_compressed_key_pages,
                    page_tables: arenas.state.page_tables,
                    token_page_table_offsets: arenas.state.token_page_table_offsets,
                    token_positions: arenas.state.token_positions,
                    indexer_query_head_count: dims.indexer_query_head_count,
                    indexer_head_dim: dims.indexer_head_dim,
                    compress_ratio: dims.indexer_compress_ratio,
                    key_block_budget: dims.indexer_key_block_budget,
                    key_blocks_per_page,
                    compressed_key_page_stride_elements: NonZeroU32::new(
                        key_blocks_per_page
                            .get()
                            .saturating_mul(dims.indexer_head_dim.get()),
                    )
                    .unwrap_or(NonZeroU32::MIN),
                    page_count: arenas.state.kv_page_count,
                    token_count: meta.token_count,
                    selected_key_block_counts: arenas.ws.qsa_selected_counts,
                    selected_key_block_indices: arenas.ws.qsa_selected_indices,
                    kv_position_offset: 0,
                }),
                DependentLaunch::AtCompletion,
            )
            .map_err(Bf16ReferenceFixtureError::SparseAttentionKernel)
    }

    fn run_qsa_prepare_qkv_and_index(
        &self,
        tokens_per_page: NonZeroU32,
    ) -> Result<(), Bf16ReferenceFixtureError> {
        let device = self.kernels.device();
        let dims = self.dims;
        let arenas = self.arenas;
        self.kernels
            .qwen4_sparse_attention()
            .launch_on_stream(
                device,
                self.stream,
                &Qwen4SparseAttentionLaunch::PrepareQkvAndWriteKvPages(PrepareQkvAndWriteKvPages {
                    query_gate_rows: arenas.ws.qsa_q_gate,
                    raw_keys: arenas.ws.qsa_k,
                    raw_values: arenas.ws.qsa_v,
                    query_norm_weight: arenas.weights.qsa_q_norm,
                    key_norm_weight: arenas.weights.qsa_k_norm,
                    rotary_inv_freq: arenas.weights.rotary_inv_freq_f32,
                    page_tables: arenas.state.page_tables,
                    token_page_table_offsets: arenas.state.token_page_table_offsets,
                    token_positions: arenas.state.token_positions,
                    epsilon: f64::from(dims.rms_norm_epsilon),
                    query_head_count: dims.full_attention_query_head_count,
                    kv_head_count: dims.full_attention_kv_head_count,
                    head_dim: dims.full_attention_head_dim,
                    rotary_dim: dims.full_attention_rotary_dim,
                    tokens_per_page,
                    kv_page_stride_elements: NonZeroU32::new(
                        dims.full_attention_kv_head_count
                            .get()
                            .saturating_mul(tokens_per_page.get())
                            .saturating_mul(dims.full_attention_head_dim.get()),
                    )
                    .unwrap_or(NonZeroU32::MIN),
                    page_count: arenas.state.kv_page_count,
                    token_count: self.meta.token_count,
                    prepared_queries: arenas.ws.qsa_prepared_q,
                    attention_gate_rows: arenas.ws.qsa_gate,
                    key_pages: arenas.state.qsa_key_pages,
                    value_pages: arenas.state.qsa_value_pages,
                    kv_position_offset: 0,
                }),
                DependentLaunch::AtCompletion,
            )
            .map_err(Bf16ReferenceFixtureError::SparseAttentionKernel)?;
        self.kernels
            .qwen4_sparse_attention()
            .launch_on_stream(
                device,
                self.stream,
                &Qwen4SparseAttentionLaunch::PrepareIndexQueries(PrepareIndexQueries {
                    index_qk_rows: arenas.ws.qsa_index_qk,
                    query_norm_weight: arenas.weights.qsa_indexer_q_norm,
                    rotary_inv_freq: arenas.weights.rotary_inv_freq_f32,
                    token_positions: arenas.state.token_positions,
                    epsilon: f64::from(dims.rms_norm_epsilon),
                    indexer_query_head_count: dims.indexer_query_head_count,
                    indexer_head_dim: dims.indexer_head_dim,
                    rotary_dim: dims.full_attention_rotary_dim,
                    token_count: self.meta.token_count,
                    prepared_indexer_queries: arenas.ws.qsa_index_q,
                }),
                DependentLaunch::AtCompletion,
            )
            .map_err(Bf16ReferenceFixtureError::SparseAttentionKernel)
    }

    fn run_qsa_projections(&self) -> Result<(), Bf16ReferenceFixtureError> {
        let dims = self.dims;
        let arenas = self.arenas;
        let q_gate_w =
            NonZeroU32::new(dims.qsa_query_width().saturating_mul(2)).unwrap_or(NonZeroU32::MIN);
        let kv_w = NonZeroU32::new(dims.qsa_kv_width()).unwrap_or(NonZeroU32::MIN);
        let idx_qk_w = NonZeroU32::new(dims.qsa_indexer_qk_width()).unwrap_or(NonZeroU32::MIN);

        self.enqueue_linear(LinearRows {
            input_rows: arenas.ws.block_input,
            weight: arenas.weights.qsa_q_proj,
            row_count: self.meta.token_count,
            input_column_count: dims.hidden_size,
            output_column_count: q_gate_w,
            output_rows: arenas.ws.qsa_q_gate,
        })?;
        self.enqueue_linear(LinearRows {
            input_rows: arenas.ws.block_input,
            weight: arenas.weights.qsa_k_proj,
            row_count: self.meta.token_count,
            input_column_count: dims.hidden_size,
            output_column_count: kv_w,
            output_rows: arenas.ws.qsa_k,
        })?;
        self.enqueue_linear(LinearRows {
            input_rows: arenas.ws.block_input,
            weight: arenas.weights.qsa_v_proj,
            row_count: self.meta.token_count,
            input_column_count: dims.hidden_size,
            output_column_count: kv_w,
            output_rows: arenas.ws.qsa_v,
        })?;
        self.enqueue_linear(LinearRows {
            input_rows: arenas.ws.block_input,
            weight: arenas.weights.qsa_indexer_qk_proj,
            row_count: self.meta.token_count,
            input_column_count: dims.hidden_size,
            output_column_count: idx_qk_w,
            output_rows: arenas.ws.qsa_index_qk,
        })
    }

    fn run_qsa_sublayer(&self, layer_prefix: &str) -> Result<(), Bf16ReferenceFixtureError> {
        let device = self.kernels.device();
        let dims = self.dims;
        let arenas = self.arenas;
        let q_w = NonZeroU32::new(dims.qsa_query_width()).unwrap_or(NonZeroU32::MIN);
        let tokens_per_page = NonZeroU32::MIN.saturating_add(TOKENS_PER_KV_PAGE.saturating_sub(1));
        let key_blocks_per_page = NonZeroU32::new(
            TOKENS_PER_KV_PAGE
                .checked_div(dims.indexer_compress_ratio.get())
                .unwrap_or(1),
        )
        .unwrap_or(NonZeroU32::MIN);

        self.upload_qsa_weights(layer_prefix)?;
        self.run_qsa_projections()?;
        self.run_qsa_prepare_qkv_and_index(tokens_per_page)?;
        self.run_qsa_compress_and_select(key_blocks_per_page)?;

        self.kernels
            .qwen4_sparse_attention()
            .launch_on_stream(
                device,
                self.stream,
                &Qwen4SparseAttentionLaunch::SparseAttendAndGate(SparseAttendAndGate {
                    prepared_queries: arenas.ws.qsa_prepared_q,
                    attention_gate_rows: arenas.ws.qsa_gate,
                    key_pages: arenas.state.qsa_key_pages,
                    value_pages: arenas.state.qsa_value_pages,
                    page_tables: arenas.state.page_tables,
                    token_page_table_offsets: arenas.state.token_page_table_offsets,
                    token_positions: arenas.state.token_positions,
                    selected_key_block_counts: arenas.ws.qsa_selected_counts,
                    selected_key_block_indices: arenas.ws.qsa_selected_indices,
                    split_k_scratch: arenas.ws.qsa_split_k_scratch,
                    query_head_count: dims.full_attention_query_head_count,
                    kv_head_count: dims.full_attention_kv_head_count,
                    head_dim: dims.full_attention_head_dim,
                    compress_ratio: dims.indexer_compress_ratio,
                    key_block_budget: dims.indexer_key_block_budget,
                    tokens_per_page,
                    kv_page_stride_elements: NonZeroU32::new(
                        dims.full_attention_kv_head_count
                            .get()
                            .saturating_mul(tokens_per_page.get())
                            .saturating_mul(dims.full_attention_head_dim.get()),
                    )
                    .unwrap_or(NonZeroU32::MIN),
                    page_count: arenas.state.kv_page_count,
                    token_count: self.meta.token_count,
                    attention_output: arenas.ws.qsa_attn_out,
                    kv_position_offset: 0,
                }),
                DependentLaunch::AtCompletion,
            )
            .map_err(Bf16ReferenceFixtureError::SparseAttentionKernel)?;

        self.enqueue_linear(LinearRows {
            input_rows: arenas.ws.qsa_attn_out,
            weight: arenas.weights.qsa_o_proj,
            row_count: self.meta.token_count,
            input_column_count: q_w,
            output_column_count: dims.hidden_size,
            output_rows: arenas.ws.block_output,
        })
    }

    fn run_readout_logits(&self) -> Result<Vec<Vec<f32>>, Bf16ReferenceFixtureError> {
        let device = self.kernels.device();
        let dims = self.dims;
        let arenas = self.arenas;
        self.run_hc_mix("model.language_model.hyper_connection_mixer")?;
        StreamingLayerArenas::upload_tensor_bytes(
            device,
            self.checkpoint,
            "lm_head.weight",
            &arenas.weights.vocab_matrix,
        )?;
        self.kernels
            .embedding_lookup()
            .enqueue_on_stream(
                device,
                self.stream,
                &EmbeddingLookupLaunch::GatherEmbeddingRows(GatherEmbeddingRows {
                    embedding_rows: arenas.ws.block_input,
                    embedding_row_count: self.meta.token_count,
                    column_count: dims.hidden_size,
                    token_ids: arenas.state.readout_row_indices,
                    token_count: self.meta.sequence_count,
                    gathered_rows: arenas.ws.readout_hidden,
                }),
            )
            .map_err(Bf16ReferenceFixtureError::EmbeddingLookupKernel)?;
        self.kernels
            .dense_projection()
            .enqueue_vocabulary_logit_projection_on_stream(
                device,
                self.stream,
                &VocabularyLogitProjection {
                    rows: LinearRows {
                        input_rows: arenas.ws.readout_hidden,
                        weight: arenas.weights.vocab_matrix,
                        row_count: self.meta.sequence_count,
                        input_column_count: dims.hidden_size,
                        output_column_count: dims.vocabulary_size,
                        output_rows: arenas.ws.logits_f32,
                    },
                },
            )
            .map_err(Bf16ReferenceFixtureError::DenseProjectionKernel)?;
        self.stream
            .synchronize(device)
            .map_err(Bf16ReferenceFixtureError::CudaDriver)?;

        let vocab = dims.vocabulary_size.get() as usize;
        let total_bytes = (self.meta.sequence_count.get() as usize)
            .saturating_mul(vocab)
            .saturating_mul(4);
        let mut raw_logits = vec![0_u8; total_bytes];
        device
            .copy_from_device(&arenas.ws.logits_f32, 0, &mut raw_logits)
            .map_err(Bf16ReferenceFixtureError::CudaDriver)?;

        Ok(raw_logits
            .chunks_exact(vocab.saturating_mul(4))
            .map(|row_bytes| {
                row_bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&word| f32::from_le_bytes(word))
                    .collect()
            })
            .collect())
    }

    fn upload_batch_metadata(&self) -> Result<(), Bf16ReferenceFixtureError> {
        let device = self.kernels.device();
        let state = &self.arenas.state;
        let meta = self.meta;
        StreamingLayerArenas::upload_u32_slice(device, &state.token_ids, &meta.token_ids)?;
        StreamingLayerArenas::upload_u32_slice(
            device,
            &state.token_positions,
            &meta.token_positions,
        )?;
        StreamingLayerArenas::upload_u32_slice(
            device,
            &state.token_page_table_offsets,
            &meta.token_page_table_offsets,
        )?;
        StreamingLayerArenas::upload_u32_slice(device, &state.page_tables, &meta.page_tables)?;
        StreamingLayerArenas::upload_u32_slice(
            device,
            &state.sequence_slots,
            &meta.sequence_slots,
        )?;
        StreamingLayerArenas::upload_u32_slice(
            device,
            &state.sequence_token_starts,
            &meta.sequence_token_starts,
        )?;
        StreamingLayerArenas::upload_u32_slice(
            device,
            &state.sequence_token_counts,
            &meta.sequence_token_counts,
        )?;
        StreamingLayerArenas::upload_u32_slice(
            device,
            &state.sequence_past_lengths,
            &meta.sequence_past_lengths,
        )?;
        StreamingLayerArenas::upload_u32_slice(
            device,
            &state.sequence_page_table_offsets,
            &meta.sequence_page_table_offsets,
        )?;
        StreamingLayerArenas::upload_u32_slice(
            device,
            &state.conv_token_chunks,
            &meta.conv_token_chunks,
        )?;
        StreamingLayerArenas::upload_u32_slice(
            device,
            &state.delta_rule_chunks,
            &meta.delta_rule_chunks,
        )?;
        StreamingLayerArenas::upload_u32_slice(
            device,
            &state.readout_row_indices,
            &meta.readout_row_indices,
        )
    }

    fn upload_gdn_weights(&self, layer_prefix: &str) -> Result<(), Bf16ReferenceFixtureError> {
        let device = self.kernels.device();
        let weights = &self.arenas.weights;
        let prefix = format!("{layer_prefix}.linear_attn");
        device
            .zero_memory(&self.arenas.state.gdn_state_pool)
            .map_err(Bf16ReferenceFixtureError::CudaDriver)?;
        StreamingLayerArenas::upload_bf16_as_f64(
            device,
            self.checkpoint,
            &format!("{prefix}.A_log"),
            &weights.gdn_decay_rates_f64,
            f64::exp,
        )?;
        StreamingLayerArenas::upload_bf16_as_f64(
            device,
            self.checkpoint,
            &format!("{prefix}.dt_bias"),
            &weights.gdn_dt_biases_f64,
            |val| val,
        )?;
        StreamingLayerArenas::upload_bf16_as_f32(
            device,
            self.checkpoint,
            &format!("{prefix}.conv1d.weight"),
            &weights.gdn_conv1d_f32,
        )?;
        StreamingLayerArenas::upload_tensor_bytes(
            device,
            self.checkpoint,
            &format!("{prefix}.in_proj_qkv.weight"),
            &weights.gdn_in_proj_qkv,
        )?;
        StreamingLayerArenas::upload_tensor_bytes(
            device,
            self.checkpoint,
            &format!("{prefix}.in_proj_z.weight"),
            &weights.gdn_in_proj_z,
        )?;
        StreamingLayerArenas::upload_tensor_bytes(
            device,
            self.checkpoint,
            &format!("{prefix}.in_proj_a.weight"),
            &weights.gdn_in_proj_a,
        )?;
        StreamingLayerArenas::upload_tensor_bytes(
            device,
            self.checkpoint,
            &format!("{prefix}.in_proj_b.weight"),
            &weights.gdn_in_proj_b,
        )?;
        StreamingLayerArenas::upload_bf16_as_f32(
            device,
            self.checkpoint,
            &format!("{prefix}.norm.weight"),
            &weights.gdn_norm_f32,
        )?;
        StreamingLayerArenas::upload_tensor_bytes(
            device,
            self.checkpoint,
            &format!("{prefix}.out_proj.weight"),
            &weights.gdn_out_proj,
        )
    }

    fn upload_moe_weights(&self, layer_prefix: &str) -> Result<(), Bf16ReferenceFixtureError> {
        let device = self.kernels.device();
        let weights = &self.arenas.weights;
        let prefix = format!("{layer_prefix}.mlp");
        StreamingLayerArenas::upload_tensor_bytes(
            device,
            self.checkpoint,
            &format!("{prefix}.gate.weight"),
            &weights.moe_router_gate,
        )?;
        StreamingLayerArenas::upload_tensor_bytes(
            device,
            self.checkpoint,
            &format!("{prefix}.shared_expert.gate_proj.weight"),
            &weights.moe_shared_gate_proj,
        )?;
        StreamingLayerArenas::upload_tensor_bytes(
            device,
            self.checkpoint,
            &format!("{prefix}.shared_expert.up_proj.weight"),
            &weights.moe_shared_up_proj,
        )?;
        StreamingLayerArenas::upload_tensor_bytes(
            device,
            self.checkpoint,
            &format!("{prefix}.shared_expert.down_proj.weight"),
            &weights.moe_shared_down_proj,
        )?;
        StreamingLayerArenas::upload_tensor_bytes(
            device,
            self.checkpoint,
            &format!("{prefix}.shared_expert_gate.weight"),
            &weights.moe_shared_expert_gate,
        )?;
        StreamingLayerArenas::upload_tensor_bytes(
            device,
            self.checkpoint,
            &format!("{prefix}.experts.gate_up_proj"),
            &weights.moe_experts_gate_up_proj,
        )?;
        StreamingLayerArenas::upload_tensor_bytes(
            device,
            self.checkpoint,
            &format!("{prefix}.experts.down_proj"),
            &weights.moe_experts_down_proj,
        )
    }

    fn upload_ple_weights(
        &self,
        sequences: &[Vec<u32>],
        layer_prefix: &str,
    ) -> Result<(), Bf16ReferenceFixtureError> {
        let device = self.kernels.device();
        let weights = &self.arenas.weights;
        let prefix = format!("{layer_prefix}.ple");
        device
            .zero_memory(&self.arenas.state.ple_conv_states)
            .map_err(Bf16ReferenceFixtureError::CudaDriver)?;
        self.arenas.upload_sparse_bf16_ple_embeddings(
            device,
            self.checkpoint,
            self.dims,
            sequences,
        )?;
        StreamingLayerArenas::upload_tensor_bytes(
            device,
            self.checkpoint,
            &format!("{prefix}.conv1d.weight"),
            &weights.ple_conv1d,
        )?;
        StreamingLayerArenas::upload_tensor_bytes(
            device,
            self.checkpoint,
            &format!("{prefix}.key_proj.weight"),
            &weights.ple_key_proj,
        )?;
        StreamingLayerArenas::upload_tensor_bytes(
            device,
            self.checkpoint,
            &format!("{prefix}.value_proj.weight"),
            &weights.ple_value_proj,
        )?;
        StreamingLayerArenas::upload_tensor_bytes(
            device,
            self.checkpoint,
            &format!("{prefix}.norm_conv.weight"),
            &weights.ple_norm_conv,
        )?;
        StreamingLayerArenas::upload_tensor_bytes(
            device,
            self.checkpoint,
            &format!("{prefix}.norm_key.weight"),
            &weights.ple_norm_key,
        )?;
        StreamingLayerArenas::upload_tensor_bytes(
            device,
            self.checkpoint,
            &format!("{prefix}.norm_query.weight"),
            &weights.ple_norm_query,
        )
    }

    fn upload_qsa_weights(&self, layer_prefix: &str) -> Result<(), Bf16ReferenceFixtureError> {
        let device = self.kernels.device();
        let weights = &self.arenas.weights;
        let prefix = format!("{layer_prefix}.self_attn");
        device
            .zero_memory(&self.arenas.state.qsa_tail_states)
            .map_err(Bf16ReferenceFixtureError::CudaDriver)?;
        StreamingLayerArenas::upload_tensor_bytes(
            device,
            self.checkpoint,
            &format!("{prefix}.q_proj.weight"),
            &weights.qsa_q_proj,
        )?;
        StreamingLayerArenas::upload_tensor_bytes(
            device,
            self.checkpoint,
            &format!("{prefix}.k_proj.weight"),
            &weights.qsa_k_proj,
        )?;
        StreamingLayerArenas::upload_tensor_bytes(
            device,
            self.checkpoint,
            &format!("{prefix}.v_proj.weight"),
            &weights.qsa_v_proj,
        )?;
        StreamingLayerArenas::upload_tensor_bytes(
            device,
            self.checkpoint,
            &format!("{prefix}.o_proj.weight"),
            &weights.qsa_o_proj,
        )?;
        StreamingLayerArenas::upload_tensor_bytes(
            device,
            self.checkpoint,
            &format!("{prefix}.q_norm.weight"),
            &weights.qsa_q_norm,
        )?;
        StreamingLayerArenas::upload_tensor_bytes(
            device,
            self.checkpoint,
            &format!("{prefix}.k_norm.weight"),
            &weights.qsa_k_norm,
        )?;
        StreamingLayerArenas::upload_tensor_bytes(
            device,
            self.checkpoint,
            &format!("{prefix}.indexer.index_qk_proj.weight"),
            &weights.qsa_indexer_qk_proj,
        )?;
        StreamingLayerArenas::upload_tensor_bytes(
            device,
            self.checkpoint,
            &format!("{prefix}.indexer.q_layernorm.weight"),
            &weights.qsa_indexer_q_norm,
        )?;
        StreamingLayerArenas::upload_tensor_bytes(
            device,
            self.checkpoint,
            &format!("{prefix}.indexer.k_layernorm.weight"),
            &weights.qsa_indexer_k_norm,
        )
    }
}

/// Streams a full Qwen4 BF16 checkpoint one layer at a time on a single GPU to compute exact BF16 logits.
pub struct Bf16LayerStreamingEvaluator<'eval> {
    kernels: &'eval KernelFamilies,
    checkpoint: &'eval ValidatedSafetensorsCheckpoint,
    dims: Qwen4ModelDimensions,
}

impl<'eval> Bf16LayerStreamingEvaluator<'eval> {
    #[must_use]
    pub const fn new(
        kernels: &'eval KernelFamilies,
        checkpoint: &'eval ValidatedSafetensorsCheckpoint,
        dims: Qwen4ModelDimensions,
    ) -> Self {
        Self {
            kernels,
            checkpoint,
            dims,
        }
    }

    /// Evaluates the last-token BF16 logits `[sequence_index][vocabulary_size]` for all `sequences` in one pass.
    ///
    /// # Errors
    ///
    /// Returns [`Bf16ReferenceFixtureError`] if any tensor read, upload, or CUDA kernel fails.
    pub fn evaluate_last_token_logits(
        &self,
        sequences: &[Vec<u32>],
    ) -> Result<Vec<Vec<f32>>, Bf16ReferenceFixtureError> {
        let meta = BatchMetadata::from_sequences(sequences)?;
        let device = self.kernels.device();
        let stream = CudaStream::new(device).map_err(Bf16ReferenceFixtureError::CudaDriver)?;
        let max_chunks = meta
            .conv_chunk_count
            .get()
            .max(meta.delta_rule_chunk_count.get());
        let arenas = StreamingLayerArenas::allocate(
            device,
            &self.dims,
            meta.token_count,
            meta.sequence_count,
            meta.kv_page_count,
            max_chunks,
        )?;

        let pass = StreamingPass {
            kernels: self.kernels,
            checkpoint: self.checkpoint,
            dims: &self.dims,
            stream: &stream,
            arenas: &arenas,
            meta: &meta,
        };
        let result = pass.run_all_layers(sequences);
        let _: Result<(), _> = stream.synchronize(device);
        let free_res = arenas.free(device);
        let stream_res = stream
            .destroy(device)
            .map_err(Bf16ReferenceFixtureError::CudaDriver);

        result.and_then(|logits| free_res.and(stream_res).map(|()| logits))
    }
}
