use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernels::add_elements::AddElements;
use mist_cuda_kernels::attend_heads::AttendHeads;
use mist_cuda_kernels::causal_convolve_channels::CausalConvolveChannels;
use mist_cuda_kernels::convolution_states::ConvolutionStates;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::delta_rule_gate_parameters::DeltaRuleGateParameters;
use mist_cuda_kernels::delta_rule_states::DeltaRuleStates;
use mist_cuda_kernels::delta_rule_token_inputs::DeltaRuleTokenInputs;
use mist_cuda_kernels::gated_delta_rule_heads::GatedDeltaRuleHeads;
use mist_cuda_kernels::gated_rms_norm_rows::GatedRmsNormRows;
use mist_cuda_kernels::gather_embedding_rows::GatherEmbeddingRows;
use mist_cuda_kernels::key_value_slots::KeyValueSlots;
use mist_cuda_kernels::l2_normalize_rows::L2NormalizeRows;
use mist_cuda_kernels::linear_rows::LinearRows;
use mist_cuda_kernels::low_rank_updated_linear_rows::LowRankUpdatedLinearRows;
use mist_cuda_kernels::rms_norm_rows::RmsNormRows;
use mist_cuda_kernels::rotate_heads::RotateHeads;
use mist_cuda_kernels::sigmoid_gate_elements::SigmoidGateElements;
use mist_cuda_kernels::state_slot_sequences::StateSlotSequences;
use mist_cuda_kernels::swiglu_elements::SwigluElements;
use mist_cuda_kernels::token_key_ranges::TokenKeyRanges;
use mist_cuda_kernels::write_key_value_slots::WriteKeyValueSlots;
use mist_cuda_memory_layout::cuda_attention_regions::CudaAttentionRegions;
use mist_cuda_memory_layout::cuda_attention_weight_regions::CudaAttentionWeightRegions;
use mist_cuda_memory_layout::cuda_delta_net_regions::CudaDeltaNetRegions;
use mist_cuda_memory_layout::cuda_delta_net_weight_regions::CudaDeltaNetWeightRegions;
use mist_cuda_memory_layout::cuda_embedding_regions::CudaEmbeddingRegions;
use mist_cuda_memory_layout::cuda_full_attention_regions::CudaFullAttentionRegions;
use mist_cuda_memory_layout::cuda_hybrid_layers_regions::CudaHybridLayersRegions;
use mist_cuda_memory_layout::cuda_hybrid_token_mixer_regions::CudaHybridTokenMixerRegions;
use mist_cuda_memory_layout::cuda_key_value_regions::CudaKeyValueRegions;
use mist_cuda_memory_layout::cuda_layer_regions::CudaLayerRegions;
use mist_cuda_memory_layout::cuda_layers_regions::CudaLayersRegions;
use mist_cuda_memory_layout::cuda_low_rank_update::CudaLowRankUpdate;
use mist_cuda_memory_layout::cuda_memory_layout::CudaMemoryLayout;
use mist_cuda_memory_layout::cuda_mlp_regions::CudaMlpRegions;
use mist_cuda_memory_layout::cuda_mlp_weight_regions::CudaMlpWeightRegions;
use mist_cuda_memory_layout::cuda_projection_adaptation::CudaProjectionAdaptation;
use mist_cuda_memory_layout::cuda_projection_weights::CudaProjectionWeights;
use mist_cuda_memory_layout::cuda_recurrent_state_regions::CudaRecurrentStateRegions;
use mist_cuda_memory_layout::cuda_rms_norm_regions::CudaRmsNormRegions;
use mist_decoder_layout::attention_heads_layout::AttentionHeadsLayout;
use mist_decoder_layout::attention_layout::AttentionLayout;
use mist_decoder_layout::delta_net_layout::DeltaNetLayout;
use mist_decoder_layout::delta_rule_heads_layout::DeltaRuleHeadsLayout;
use mist_decoder_layout::embedding_layout::EmbeddingLayout;
use mist_decoder_layout::full_attention_layout::FullAttentionLayout;
use mist_decoder_layout::gated_delta_net_layout::GatedDeltaNetLayout;
use mist_decoder_layout::projection_layout::ProjectionLayout;
use mist_decoder_layout::projection_shape::ProjectionShape;
use mist_decoder_layout::swiglu_mlp_layout::SwigluMlpLayout;
use mist_dtype::safetensors_dtype::SafetensorsDtype;

use crate::attention_shape::AttentionShape;
use crate::cuda_backend_error::CudaBackendError;
use crate::delta_net_shape::DeltaNetShape;
use crate::projection_output::ProjectionOutput;
use crate::round_batch::RoundBatch;
use crate::step_limits::StepLimits;

#[derive(Clone, Copy, Debug)]
pub struct CudaForwardPass<'backend> {
    pub kernels: &'backend CudaKernels,
    pub memory: &'backend CudaMemoryLayout,
    pub limits: &'backend StepLimits,
}

impl CudaForwardPass<'_> {
    /// # Errors
    ///
    /// Returns the [`CudaBackendError`] of metadata that cannot be written, of widths whose element counts exceed 32 bits, or of a kernel that fails.
    pub fn run(&self, round: &RoundBatch<'_, '_>) -> Result<(), CudaBackendError> {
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
            attention:
                CudaAttentionRegions {
                    layout: attention_layout,
                    ..
                },
            layers,
            final_norm,
            workspace,
            ..
        } = self.memory;

        self.upload_metadata(round)
            .and_then(|()| Self::attention_shape(attention_layout, round.token_count))
            .and_then(|attention_shape| {
                let gather_embedding_rows = GatherEmbeddingRows {
                    embedding_rows: rows,
                    embedding_row_count: row_count.get(),
                    column_count: *width,
                    token_ids: &workspace.metadata.token_ids,
                    token_count: round.token_count,
                    gathered_rows: &workspace.hidden,
                };

                match dtype {
                    SafetensorsDtype::Bf16 => {
                        self.kernels.gather_embedding_rows(gather_embedding_rows)
                    }
                    SafetensorsDtype::F32 => self
                        .kernels
                        .gather_f32_embedding_rows(gather_embedding_rows),
                }
                .map_err(CudaBackendError::KernelFailed)
                .map(|()| attention_shape)
            })
            .and_then(|attention_shape| {
                Self::element_count(round.token_count, *width).and_then(|hidden_elements| {
                    self.run_layers(layers, round, *width, hidden_elements, attention_shape)
                })
            })
            .and_then(|()| {
                self.rms_norm(
                    final_norm,
                    &workspace.hidden,
                    round.token_count,
                    *width,
                    &workspace.final_hidden,
                )
            })
    }

    fn attend(
        &self,
        layout: &FullAttentionLayout,
        weights: &CudaAttentionWeightRegions,
        cache: &CudaKeyValueRegions,
        round: &RoundBatch<'_, '_>,
        hidden_width: NonZeroU32,
        shape: AttentionShape,
    ) -> Result<(), CudaBackendError> {
        self.project_attention_inputs(weights, round.token_count, hidden_width, shape)
            .and_then(|()| {
                self.normalize_and_rotate_heads(layout, weights, round.token_count, shape)
            })
            .and_then(|()| self.write_and_attend(cache, round))
    }

    fn attention_shape(
        AttentionLayout {
            heads:
                AttentionHeadsLayout {
                    query_head_count,
                    key_value_head_count,
                    head_dimension,
                },
            rotary_position_embedding,
            ..
        }: &AttentionLayout,
        token_count: NonZeroU32,
    ) -> Result<AttentionShape, CudaBackendError> {
        let rotary_pairs_absent = CudaBackendError::RotaryPairsAbsent;

        Self::element_count(*query_head_count, *head_dimension).and_then(|query_width| {
            Self::element_count(*key_value_head_count, *head_dimension).and_then(
                |key_value_width| {
                    Self::element_count(token_count, *query_head_count).and_then(|query_rows| {
                        Self::element_count(token_count, *key_value_head_count).and_then(
                            |key_value_rows| {
                                Self::element_count(token_count, query_width).and_then(
                                    |query_elements| {
                                        NonZeroU32::new(
                                            rotary_position_embedding
                                                .rotated_dimensions_per_head
                                                .get()
                                                / 2,
                                        )
                                        .ok_or(rotary_pairs_absent)
                                        .map(
                                            |rotated_pair_count| AttentionShape {
                                                query_width,
                                                key_value_width,
                                                query_rows,
                                                key_value_rows,
                                                query_elements,
                                                rotated_pair_count,
                                            },
                                        )
                                    },
                                )
                            },
                        )
                    })
                },
            )
        })
    }

    fn convolve_delta_net_inputs(
        &self,
        CudaDeltaNetRegions {
            layout:
                DeltaNetLayout {
                    convolution_kernel_size,
                    ..
                },
            workspace: delta_net,
            ..
        }: &CudaDeltaNetRegions,
        CudaDeltaNetWeightRegions {
            query_convolution_kernels,
            key_convolution_kernels,
            value_convolution_kernels,
            ..
        }: &CudaDeltaNetWeightRegions,
        CudaRecurrentStateRegions {
            query_convolution,
            key_convolution,
            value_convolution,
            ..
        }: &CudaRecurrentStateRegions,
        RoundBatch {
            token_count,
            sequence_count,
            ..
        }: &RoundBatch<'_, '_>,
        DeltaNetShape {
            query_key_width,
            value_width,
            ..
        }: DeltaNetShape,
    ) -> Result<(), CudaBackendError> {
        let convolve = |inputs: &CudaDeviceRegion,
                        channel_kernels: &CudaDeviceRegion,
                        states: &CudaDeviceRegion,
                        channel_count: NonZeroU32,
                        outputs: &CudaDeviceRegion| {
            self.kernels
                .causal_convolve_channels(CausalConvolveChannels {
                    inputs,
                    channel_kernels,
                    token_count: *token_count,
                    sequences: self.state_slot_sequences(*sequence_count),
                    states: ConvolutionStates {
                        states,
                        state_slot_count: self.limits.state_slot_count,
                        channel_count,
                        kernel_size: *convolution_kernel_size,
                    },
                    outputs,
                })
                .map_err(CudaBackendError::KernelFailed)
        };

        convolve(
            &delta_net.queries,
            query_convolution_kernels,
            &query_convolution.region,
            query_key_width,
            &delta_net.convolved_queries,
        )
        .and_then(|()| {
            convolve(
                &delta_net.keys,
                key_convolution_kernels,
                &key_convolution.region,
                query_key_width,
                &delta_net.convolved_keys,
            )
        })
        .and_then(|()| {
            convolve(
                &delta_net.values,
                value_convolution_kernels,
                &value_convolution.region,
                value_width,
                &delta_net.convolved_values,
            )
        })
    }

    fn delta_net_shape(
        DeltaNetLayout {
            heads:
                DeltaRuleHeadsLayout {
                    query_key_head_count,
                    query_key_head_dimension,
                    value_head_count,
                    value_head_dimension,
                },
            ..
        }: &DeltaNetLayout,
        token_count: NonZeroU32,
    ) -> Result<DeltaNetShape, CudaBackendError> {
        Self::element_count(*query_key_head_count, *query_key_head_dimension).and_then(
            |query_key_width| {
                Self::element_count(*value_head_count, *value_head_dimension).and_then(
                    |value_width| {
                        Self::element_count(token_count, *query_key_head_count).and_then(
                            |query_key_rows| {
                                Self::element_count(token_count, *value_head_count).map(
                                    |value_rows| DeltaNetShape {
                                        query_key_width,
                                        value_width,
                                        query_key_rows,
                                        value_rows,
                                    },
                                )
                            },
                        )
                    },
                )
            },
        )
    }

    fn element_count(
        rows: NonZeroU32,
        columns: NonZeroU32,
    ) -> Result<NonZeroU32, CudaBackendError> {
        let element_count_overflow = CudaBackendError::ElementCountExceedsU32 {
            rows: rows.get(),
            columns: columns.get(),
        };

        rows.checked_mul(columns).ok_or(element_count_overflow)
    }

    fn mix_full_attention(
        &self,
        CudaFullAttentionRegions {
            layout,
            query,
            weights,
            cache,
        }: &CudaFullAttentionRegions,
        round: &RoundBatch<'_, '_>,
        hidden_width: NonZeroU32,
        attention_shape: AttentionShape,
    ) -> Result<(), CudaBackendError> {
        let workspace = &self.memory.workspace;
        let attention = &workspace.attention;

        self.project(
            &workspace.normalized,
            query,
            round.token_count,
            hidden_width,
            [ProjectionOutput {
                output_width: attention_shape.query_width,
                output_rows: &attention.queries,
            }],
        )
        .and_then(|()| self.attend(layout, weights, cache, round, hidden_width, attention_shape))
        .and_then(|()| {
            self.project_layout(
                &attention.attended,
                &weights.output,
                &layout.output_projection,
                round.token_count,
                &workspace.mixed,
            )
        })
    }

    fn mix_hybrid_token_mixer(
        &self,
        token_mixer: &CudaHybridTokenMixerRegions,
        round: &RoundBatch<'_, '_>,
        hidden_width: NonZeroU32,
        attention_shape: AttentionShape,
        delta_net: &CudaDeltaNetRegions,
        delta_net_shape: DeltaNetShape,
    ) -> Result<(), CudaBackendError> {
        let workspace = &self.memory.workspace;
        let attention = &workspace.attention;

        match token_mixer {
            CudaHybridTokenMixerRegions::GatedDeltaNet {
                layout,
                weights,
                cache,
            } => self
                .project_delta_net_inputs(
                    delta_net,
                    weights,
                    round.token_count,
                    hidden_width,
                    delta_net_shape,
                )
                .and_then(|()| {
                    self.convolve_delta_net_inputs(
                        delta_net,
                        weights,
                        cache,
                        round,
                        delta_net_shape,
                    )
                })
                .and_then(|()| {
                    self.run_delta_rule(delta_net, weights, cache, round, delta_net_shape)
                })
                .and_then(|()| {
                    self.project_delta_net_outputs(
                        layout,
                        delta_net,
                        weights,
                        round.token_count,
                        delta_net_shape,
                    )
                }),
            CudaHybridTokenMixerRegions::GatedFullAttention {
                layout,
                query_and_gate,
                weights,
                cache,
            } => self
                .project(
                    &workspace.normalized,
                    query_and_gate,
                    round.token_count,
                    hidden_width,
                    [
                        ProjectionOutput {
                            output_width: attention_shape.query_width,
                            output_rows: &attention.queries,
                        },
                        ProjectionOutput {
                            output_width: attention_shape.query_width,
                            output_rows: &attention.gates,
                        },
                    ],
                )
                .and_then(|()| {
                    self.attend(layout, weights, cache, round, hidden_width, attention_shape)
                })
                .and_then(|()| {
                    self.kernels
                        .sigmoid_gate_elements(SigmoidGateElements {
                            values: &attention.attended,
                            gates: &attention.gates,
                            element_count: attention_shape.query_elements,
                            output: &attention.gated,
                        })
                        .map_err(CudaBackendError::KernelFailed)
                })
                .and_then(|()| {
                    self.project_layout(
                        &attention.gated,
                        &weights.output,
                        &layout.output_projection,
                        round.token_count,
                        &workspace.mixed,
                    )
                }),
        }
    }

    fn normalize_and_rotate_heads(
        &self,
        FullAttentionLayout {
            query_norm,
            key_norm,
            ..
        }: &FullAttentionLayout,
        CudaAttentionWeightRegions {
            query_norm_scale,
            key_norm_scale,
            ..
        }: &CudaAttentionWeightRegions,
        token_count: NonZeroU32,
        AttentionShape {
            query_rows,
            key_value_rows,
            rotated_pair_count,
            ..
        }: AttentionShape,
    ) -> Result<(), CudaBackendError> {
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
            rotary_inverse_frequencies,
            ..
        } = &self.memory.attention;

        self.rms_norm_rows(
            &attention.queries,
            query_norm_scale,
            query_norm.epsilon,
            query_rows,
            *head_dimension,
            &attention.normalized_queries,
        )
        .and_then(|()| {
            self.rms_norm_rows(
                &attention.keys,
                key_norm_scale,
                key_norm.epsilon,
                key_value_rows,
                *head_dimension,
                &attention.normalized_keys,
            )
        })
        .and_then(|()| {
            self.rotate(
                &attention.normalized_queries,
                rotary_inverse_frequencies,
                token_count,
                *query_head_count,
                *head_dimension,
                rotated_pair_count,
            )
        })
        .and_then(|()| {
            self.rotate(
                &attention.normalized_keys,
                rotary_inverse_frequencies,
                token_count,
                *key_value_head_count,
                *head_dimension,
                rotated_pair_count,
            )
        })
    }

    fn project<const PIECE_COUNT: usize>(
        &self,
        input_rows: &CudaDeviceRegion,
        CudaProjectionWeights { pieces, adaptation }: &CudaProjectionWeights<PIECE_COUNT>,
        row_count: NonZeroU32,
        input_column_count: NonZeroU32,
        outputs: [ProjectionOutput<'_>; PIECE_COUNT],
    ) -> Result<(), CudaBackendError> {
        match adaptation {
            CudaProjectionAdaptation::LowRank(low_rank_update) => {
                let CudaLowRankUpdate {
                    down,
                    up_pieces,
                    rank,
                    scale,
                } = low_rank_update.as_ref();
                let low_rank_rows = &self.memory.workspace.low_rank_rows;

                self.kernels
                    .f32_weight_logit_rows(LinearRows {
                        input_rows,
                        weight: down,
                        row_count,
                        input_column_count,
                        output_column_count: *rank,
                        output_rows: low_rank_rows,
                    })
                    .and_then(|()| {
                        pieces.iter().zip(up_pieces).zip(outputs).try_for_each(
                            |(
                                (piece, up_piece),
                                ProjectionOutput {
                                    output_width,
                                    output_rows,
                                },
                            )| {
                                self.kernels.low_rank_updated_linear_rows(
                                    LowRankUpdatedLinearRows {
                                        linear_rows: LinearRows {
                                            input_rows,
                                            weight: piece,
                                            row_count,
                                            input_column_count,
                                            output_column_count: output_width,
                                            output_rows,
                                        },
                                        low_rank_rows,
                                        up_weight: up_piece,
                                        rank: *rank,
                                        scale: *scale,
                                    },
                                )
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
                    self.kernels.linear_rows(LinearRows {
                        input_rows,
                        weight: piece,
                        row_count,
                        input_column_count,
                        output_column_count: output_width,
                        output_rows,
                    })
                },
            ),
        }
        .map_err(CudaBackendError::KernelFailed)
    }

    fn project_attention_inputs(
        &self,
        CudaAttentionWeightRegions { key, value, .. }: &CudaAttentionWeightRegions,
        token_count: NonZeroU32,
        hidden_width: NonZeroU32,
        AttentionShape {
            key_value_width, ..
        }: AttentionShape,
    ) -> Result<(), CudaBackendError> {
        let workspace = &self.memory.workspace;
        let attention = &workspace.attention;

        self.project(
            &workspace.normalized,
            key,
            token_count,
            hidden_width,
            [ProjectionOutput {
                output_width: key_value_width,
                output_rows: &attention.keys,
            }],
        )
        .and_then(|()| {
            self.project(
                &workspace.normalized,
                value,
                token_count,
                hidden_width,
                [ProjectionOutput {
                    output_width: key_value_width,
                    output_rows: &attention.values,
                }],
            )
        })
    }

    fn project_delta_net_inputs(
        &self,
        CudaDeltaNetRegions {
            layout:
                DeltaNetLayout {
                    heads:
                        DeltaRuleHeadsLayout {
                            value_head_count, ..
                        },
                    ..
                },
            workspace: delta_net,
            ..
        }: &CudaDeltaNetRegions,
        CudaDeltaNetWeightRegions {
            query_key_value,
            output_gate,
            beta,
            decay,
            ..
        }: &CudaDeltaNetWeightRegions,
        token_count: NonZeroU32,
        hidden_width: NonZeroU32,
        DeltaNetShape {
            query_key_width,
            value_width,
            ..
        }: DeltaNetShape,
    ) -> Result<(), CudaBackendError> {
        let workspace = &self.memory.workspace;
        let project = |weights: &CudaProjectionWeights<1>,
                       output_width: NonZeroU32,
                       output_rows: &CudaDeviceRegion| {
            self.project(
                &workspace.normalized,
                weights,
                token_count,
                hidden_width,
                [ProjectionOutput {
                    output_width,
                    output_rows,
                }],
            )
        };

        self.project(
            &workspace.normalized,
            query_key_value,
            token_count,
            hidden_width,
            [
                ProjectionOutput {
                    output_width: query_key_width,
                    output_rows: &delta_net.queries,
                },
                ProjectionOutput {
                    output_width: query_key_width,
                    output_rows: &delta_net.keys,
                },
                ProjectionOutput {
                    output_width: value_width,
                    output_rows: &delta_net.values,
                },
            ],
        )
        .and_then(|()| project(output_gate, value_width, &delta_net.output_gates))
        .and_then(|()| project(beta, *value_head_count, &delta_net.beta_inputs))
        .and_then(|()| project(decay, *value_head_count, &delta_net.decay_inputs))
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
                DeltaNetLayout {
                    heads:
                        DeltaRuleHeadsLayout {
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
        token_count: NonZeroU32,
        DeltaNetShape { value_rows, .. }: DeltaNetShape,
    ) -> Result<(), CudaBackendError> {
        let workspace = &self.memory.workspace;

        self.kernels
            .gated_rms_norm_rows(GatedRmsNormRows {
                input_rows: &delta_net.delta_outputs,
                gate_rows: &delta_net.output_gates,
                scale: norm_scale,
                epsilon: output_norm.epsilon,
                row_count: value_rows,
                column_count: *value_head_dimension,
                output_rows: &delta_net.normalized_outputs,
            })
            .map_err(CudaBackendError::KernelFailed)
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

    fn project_layout(
        &self,
        input_rows: &CudaDeviceRegion,
        weights: &CudaProjectionWeights<1>,
        ProjectionLayout {
            shape:
                ProjectionShape {
                    input_width,
                    output_width,
                },
            ..
        }: &ProjectionLayout,
        row_count: NonZeroU32,
        output_rows: &CudaDeviceRegion,
    ) -> Result<(), CudaBackendError> {
        self.project(
            input_rows,
            weights,
            row_count,
            *input_width,
            [ProjectionOutput {
                output_width: *output_width,
                output_rows,
            }],
        )
    }

    fn rms_norm(
        &self,
        CudaRmsNormRegions { layout, scale }: &CudaRmsNormRegions,
        input_rows: &CudaDeviceRegion,
        row_count: NonZeroU32,
        column_count: NonZeroU32,
        output_rows: &CudaDeviceRegion,
    ) -> Result<(), CudaBackendError> {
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
        row_count: NonZeroU32,
        column_count: NonZeroU32,
        output_rows: &CudaDeviceRegion,
    ) -> Result<(), CudaBackendError> {
        self.kernels
            .rms_norm_rows(RmsNormRows {
                input_rows,
                scale,
                epsilon,
                row_count,
                column_count,
                output_rows,
            })
            .map_err(CudaBackendError::KernelFailed)
    }

    fn rotate(
        &self,
        heads: &CudaDeviceRegion,
        inverse_frequencies: &CudaDeviceRegion,
        token_count: NonZeroU32,
        head_count: NonZeroU32,
        head_column_count: NonZeroU32,
        rotated_pair_count: NonZeroU32,
    ) -> Result<(), CudaBackendError> {
        self.kernels
            .rotate_heads(RotateHeads {
                heads,
                positions: &self.memory.workspace.metadata.token_positions,
                inverse_frequencies,
                token_count,
                head_count,
                head_column_count,
                rotated_pair_count,
            })
            .map_err(CudaBackendError::KernelFailed)
    }

    fn run_delta_rule(
        &self,
        CudaDeltaNetRegions {
            layout:
                DeltaNetLayout {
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
            query_scale,
            workspace: delta_net,
        }: &CudaDeltaNetRegions,
        CudaDeltaNetWeightRegions {
            a_logs, dt_biases, ..
        }: &CudaDeltaNetWeightRegions,
        CudaRecurrentStateRegions { delta_rule, .. }: &CudaRecurrentStateRegions,
        RoundBatch {
            token_count,
            sequence_count,
            ..
        }: &RoundBatch<'_, '_>,
        DeltaNetShape { query_key_rows, .. }: DeltaNetShape,
    ) -> Result<(), CudaBackendError> {
        let normalize =
            |input_rows: &CudaDeviceRegion, scale: f64, output_rows: &CudaDeviceRegion| {
                self.kernels.l2_normalize_rows(L2NormalizeRows {
                    input_rows,
                    row_count: query_key_rows,
                    column_count: *query_key_head_dimension,
                    epsilon: *l2_norm_epsilon,
                    scale,
                    output_rows,
                })
            };

        normalize(
            &delta_net.convolved_queries,
            *query_scale,
            &delta_net.normalized_queries,
        )
        .and_then(|()| normalize(&delta_net.convolved_keys, 1.0, &delta_net.normalized_keys))
        .and_then(|()| {
            self.kernels.gated_delta_rule_heads(GatedDeltaRuleHeads {
                token_inputs: DeltaRuleTokenInputs {
                    queries: &delta_net.normalized_queries,
                    keys: &delta_net.normalized_keys,
                    values: &delta_net.convolved_values,
                    decay_inputs: &delta_net.decay_inputs,
                    beta_inputs: &delta_net.beta_inputs,
                    token_count: *token_count,
                },
                gate_parameters: DeltaRuleGateParameters { a_logs, dt_biases },
                sequences: self.state_slot_sequences(*sequence_count),
                states: DeltaRuleStates {
                    states: &delta_rule.region,
                    state_slot_count: self.limits.state_slot_count,
                    value_head_count: *value_head_count,
                    query_key_head_count: *query_key_head_count,
                    key_dimension: *query_key_head_dimension,
                    value_dimension: *value_head_dimension,
                },
                outputs: &delta_net.delta_outputs,
            })
        })
        .map_err(CudaBackendError::KernelFailed)
    }

    fn run_layer<TTokenMixer>(
        &self,
        CudaLayerRegions {
            input_norm,
            token_mixer,
            post_attention_norm,
            mlp:
                CudaMlpRegions {
                    layout: SwigluMlpLayout { gate, down, .. },
                    weights:
                        CudaMlpWeightRegions {
                            gate: gate_weight,
                            up: up_weight,
                            down: down_weight,
                        },
                },
        }: &CudaLayerRegions<TTokenMixer>,
        &RoundBatch { token_count, .. }: &RoundBatch<'_, '_>,
        hidden_width: NonZeroU32,
        hidden_elements: NonZeroU32,
        mix_tokens: &dyn Fn(&TTokenMixer) -> Result<(), CudaBackendError>,
    ) -> Result<(), CudaBackendError> {
        let workspace = &self.memory.workspace;
        let intermediate_width = gate.shape.output_width;

        self.rms_norm(
            input_norm,
            &workspace.hidden,
            token_count,
            hidden_width,
            &workspace.normalized,
        )
        .and_then(|()| mix_tokens(token_mixer))
        .and_then(|()| {
            self.kernels
                .add_elements(AddElements {
                    left: &workspace.hidden,
                    right: &workspace.mixed,
                    element_count: hidden_elements,
                    output: &workspace.residual,
                })
                .map_err(CudaBackendError::KernelFailed)
                .and_then(|()| {
                    self.rms_norm(
                        post_attention_norm,
                        &workspace.residual,
                        token_count,
                        hidden_width,
                        &workspace.normalized,
                    )
                })
                .and_then(|()| {
                    self.project(
                        &workspace.normalized,
                        gate_weight,
                        token_count,
                        hidden_width,
                        [ProjectionOutput {
                            output_width: intermediate_width,
                            output_rows: &workspace.mlp.gates,
                        }],
                    )
                })
                .and_then(|()| {
                    self.project(
                        &workspace.normalized,
                        up_weight,
                        token_count,
                        hidden_width,
                        [ProjectionOutput {
                            output_width: intermediate_width,
                            output_rows: &workspace.mlp.ups,
                        }],
                    )
                })
                .and_then(|()| Self::element_count(token_count, intermediate_width))
                .and_then(|intermediate_elements| {
                    self.kernels
                        .swiglu_elements(SwigluElements {
                            gate: &workspace.mlp.gates,
                            up: &workspace.mlp.ups,
                            element_count: intermediate_elements,
                            output: &workspace.mlp.activated,
                        })
                        .map_err(CudaBackendError::KernelFailed)
                })
                .and_then(|()| {
                    self.project_layout(
                        &workspace.mlp.activated,
                        down_weight,
                        down,
                        token_count,
                        &workspace.mixed,
                    )
                })
                .and_then(|()| {
                    self.kernels
                        .add_elements(AddElements {
                            left: &workspace.residual,
                            right: &workspace.mixed,
                            element_count: hidden_elements,
                            output: &workspace.hidden,
                        })
                        .map_err(CudaBackendError::KernelFailed)
                })
        })
    }

    fn run_layers(
        &self,
        layers: &CudaLayersRegions,
        round: &RoundBatch<'_, '_>,
        hidden_width: NonZeroU32,
        hidden_elements: NonZeroU32,
        attention_shape: AttentionShape,
    ) -> Result<(), CudaBackendError> {
        match layers {
            CudaLayersRegions::FullAttention(layers) => layers.iter().try_for_each(|layer| {
                self.run_layer(
                    layer,
                    round,
                    hidden_width,
                    hidden_elements,
                    &|token_mixer| {
                        self.mix_full_attention(token_mixer, round, hidden_width, attention_shape)
                    },
                )
            }),
            CudaLayersRegions::Hybrid(CudaHybridLayersRegions { delta_net, layers }) => {
                Self::delta_net_shape(&delta_net.layout, round.token_count).and_then(
                    |delta_net_shape| {
                        layers.iter().try_for_each(|layer| {
                            self.run_layer(
                                layer,
                                round,
                                hidden_width,
                                hidden_elements,
                                &|token_mixer| {
                                    self.mix_hybrid_token_mixer(
                                        token_mixer,
                                        round,
                                        hidden_width,
                                        attention_shape,
                                        delta_net,
                                        delta_net_shape,
                                    )
                                },
                            )
                        })
                    },
                )
            }
        }
    }

    const fn state_slot_sequences(&self, sequence_count: NonZeroU32) -> StateSlotSequences<'_> {
        let metadata = &self.memory.workspace.metadata;

        StateSlotSequences {
            token_starts: &metadata.sequence_token_starts,
            token_counts: &metadata.sequence_token_counts,
            state_slots: &metadata.sequence_state_slots,
            sequence_count,
        }
    }

    fn upload_metadata(
        &self,
        RoundBatch { metadata, .. }: &RoundBatch<'_, '_>,
    ) -> Result<(), CudaBackendError> {
        let regions = &self.memory.workspace.metadata;
        let write = |region: &CudaDeviceRegion, values: &[u32]| {
            self.kernels
                .device()
                .copy_to_device(
                    region,
                    0,
                    &values
                        .iter()
                        .flat_map(|value| value.to_le_bytes())
                        .collect::<Vec<u8>>(),
                )
                .map_err(CudaBackendError::StepMetadataNotWritten)
        };

        write(&regions.token_ids, &metadata.token_ids)
            .and_then(|()| write(&regions.token_positions, &metadata.token_positions))
            .and_then(|()| {
                write(
                    &regions.token_key_value_slots,
                    &metadata.token_key_value_slots,
                )
            })
            .and_then(|()| {
                write(
                    &regions.token_page_table_offsets,
                    &metadata.token_page_table_offsets,
                )
            })
            .and_then(|()| write(&regions.readout_row_indices, &metadata.readout_row_indices))
            .and_then(|()| write(&regions.page_table, &metadata.page_table))
            .and_then(|()| {
                write(
                    &regions.sequence_token_starts,
                    &metadata.sequence_token_starts,
                )
            })
            .and_then(|()| {
                write(
                    &regions.sequence_token_counts,
                    &metadata.sequence_token_counts,
                )
            })
            .and_then(|()| {
                write(
                    &regions.sequence_state_slots,
                    &metadata.sequence_state_slots,
                )
            })
    }

    fn write_and_attend(
        &self,
        CudaKeyValueRegions { keys, values }: &CudaKeyValueRegions,
        RoundBatch {
            token_count,
            page_table_entry_count,
            ..
        }: &RoundBatch<'_, '_>,
    ) -> Result<(), CudaBackendError> {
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
        let key_value_slots = KeyValueSlots {
            key_slots: &keys.region,
            value_slots: &values.region,
            slot_count: self.limits.key_value_slot_count,
            tokens_per_page: self.limits.tokens_per_kv_page,
            key_value_head_count: *key_value_head_count,
            head_dimension: *head_dimension,
        };

        self.kernels
            .write_key_value_slots(WriteKeyValueSlots {
                new_keys: &attention.normalized_keys,
                new_values: &attention.values,
                token_slots: &metadata.token_key_value_slots,
                token_count: *token_count,
                key_value_slots,
            })
            .and_then(|()| {
                self.kernels.attend_heads(AttendHeads {
                    queries: &attention.normalized_queries,
                    query_head_count: *query_head_count,
                    token_count: *token_count,
                    key_value_slots,
                    token_key_ranges: TokenKeyRanges {
                        page_table: &metadata.page_table,
                        page_table_entry_count: *page_table_entry_count,
                        token_page_table_offsets: &metadata.token_page_table_offsets,
                        token_positions: &metadata.token_positions,
                    },
                    scale: *score_scale,
                    output: &attention.attended,
                })
            })
            .map_err(CudaBackendError::KernelFailed)
    }
}
