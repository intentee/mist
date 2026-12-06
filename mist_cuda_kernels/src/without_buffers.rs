use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::accumulate_running_absolute_maximum_of_rows::AccumulateRunningAbsoluteMaximumOfRows;
use crate::accumulate_upper_triangle_of_column_gram::AccumulateUpperTriangleOfColumnGram;
use crate::add_rms_norm_and_quantize_rows::AddRmsNormAndQuantizeRows;
use crate::add_rms_norm_rows::AddRmsNormRows;
use crate::affine_rows::AffineRows;
use crate::attend_heads::AttendHeads;
use crate::attention_head_normalization::AttentionHeadNormalization;
use crate::attention_key_splits::AttentionKeySplits;
use crate::calibration_kernel_launch::CalibrationKernelLaunch;
use crate::causal_convolve_channels::CausalConvolveChannels;
use crate::combine_expert_outputs::CombineExpertOutputs;
use crate::convolution_states::ConvolutionStates;
use crate::convolve_channels_and_derive_token_gates::ConvolveChannelsAndDeriveTokenGates;
use crate::delta_rule_chunk_coefficients::DeltaRuleChunkCoefficients;
use crate::delta_rule_decay_parameters::DeltaRuleDecayParameters;
use crate::delta_rule_states::DeltaRuleStates;
use crate::delta_rule_token_gate_inputs::DeltaRuleTokenGateInputs;
use crate::delta_rule_token_inputs::DeltaRuleTokenInputs;
use crate::derive_delta_rule_inputs::DeriveDeltaRuleInputs;
use crate::derive_delta_rule_token_gates::DeriveDeltaRuleTokenGates;
use crate::derive_rotary_cosines_and_sines::DeriveRotaryCosinesAndSines;
use crate::expert_tiles::ExpertTiles;
use crate::fp8_e4m3_linear_rows::Fp8E4m3LinearRows;
use crate::fp8_e4m3_split_output_linear_rows::Fp8E4m3SplitOutputLinearRows;
use crate::fp8_e4m3_token_rows::Fp8E4m3TokenRows;
use crate::fp8_e4m3_weight::Fp8E4m3Weight;
use crate::gated_delta_rule_heads::GatedDeltaRuleHeads;
use crate::gated_rms_norm_rows::GatedRmsNormRows;
use crate::gather_embedding_rows::GatherEmbeddingRows;
use crate::group_expert_assignments::GroupExpertAssignments;
use crate::kernel_launch::KernelLaunch;
use crate::kv_cache_element::KvCacheElement;
use crate::kv_cells::KvCells;
use crate::layer_norm_rows::LayerNormRows;
use crate::linear_rows::LinearRows;
use crate::low_rank_updated_linear_rows::LowRankUpdatedLinearRows;
use crate::normalize_and_rotate_attention_heads::NormalizeAndRotateAttentionHeads;
use crate::normalize_delta_rule_heads_and_derive_chunk_coefficients::NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients;
use crate::normalized_rows_quantization::NormalizedRowsQuantization;
use crate::nvfp4_expert_input_rows::Nvfp4ExpertInputRows;
use crate::nvfp4_expert_linear_rows::Nvfp4ExpertLinearRows;
use crate::nvfp4_expert_weights::Nvfp4ExpertWeights;
use crate::nvfp4_linear_rows::Nvfp4LinearRows;
use crate::nvfp4_quantized_rows::Nvfp4QuantizedRows;
use crate::nvfp4_weight::Nvfp4Weight;
use crate::paired_bf16_projection::PairedBf16Projection;
use crate::paired_fp8_e4m3_and_bf16_projections::PairedFp8E4m3AndBf16Projections;
use crate::projection_output_segment::ProjectionOutputSegment;
use crate::projection_output_segments::ProjectionOutputSegments;
use crate::quantize_fp8_e4m3_token_rows::QuantizeFp8E4m3TokenRows;
use crate::quantize_nvfp4_token_rows::QuantizeNvfp4TokenRows;
use crate::recurrent_state_fragments::RecurrentStateFragments;
use crate::rms_norm_rows::RmsNormRows;
use crate::route_tokens::RouteTokens;
use crate::scatter_rows::ScatterRows;
use crate::segment_chunks::SegmentChunks;
use crate::sigmoid_gate_elements::SigmoidGateElements;
use crate::slotted_sequences::SlottedSequences;
use crate::split_output_linear_rows::SplitOutputLinearRows;
use crate::static_kv_cache_scales::StaticKvCacheScales;
use crate::swiglu_and_quantize_nvfp4_grouped_rows::SwigluAndQuantizeNvfp4GroupedRows;
use crate::swiglu_and_quantize_nvfp4_rows::SwigluAndQuantizeNvfp4Rows;
use crate::swiglu_rows::SwigluRows;
use crate::token_key_ranges::TokenKeyRanges;
use crate::token_row_columns::TokenRowColumns;
use crate::write_kv_cells::WriteKvCells;

pub trait WithoutBuffers {
    fn without_buffers(self) -> Self;
}

impl WithoutBuffers for CudaDeviceRegion {
    fn without_buffers(self) -> Self {
        Self {
            device_pointer: 0,
            byte_count: 0,
        }
    }
}

impl<TElement: WithoutBuffers, const ELEMENT_COUNT: usize> WithoutBuffers
    for [TElement; ELEMENT_COUNT]
{
    fn without_buffers(self) -> Self {
        self.map(WithoutBuffers::without_buffers)
    }
}

impl<TCount> WithoutBuffers for AccumulateRunningAbsoluteMaximumOfRows<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            rows: self.rows.without_buffers(),
            running_maximum: self.running_maximum.without_buffers(),
            ..self
        }
    }
}

impl<TCount> WithoutBuffers for AccumulateUpperTriangleOfColumnGram<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            rows: self.rows.without_buffers(),
            gram: self.gram.without_buffers(),
            ..self
        }
    }
}

impl<TCount> WithoutBuffers for AddRmsNormAndQuantizeRows<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            norm: self.norm.without_buffers(),
            quantization: self.quantization.without_buffers(),
        }
    }
}

impl<TCount> WithoutBuffers for AddRmsNormRows<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            residual_rows: self.residual_rows.without_buffers(),
            branch_rows: self.branch_rows.without_buffers(),
            sum_rows: self.sum_rows.without_buffers(),
            scale: self.scale.without_buffers(),
            normalized_rows: self.normalized_rows.without_buffers(),
            ..self
        }
    }
}

impl<TCount> WithoutBuffers for AffineRows<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            projection: self.projection.without_buffers(),
            bias: self.bias.without_buffers(),
        }
    }
}

impl<TCount> WithoutBuffers for AttendHeads<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            queries: self.queries.without_buffers(),
            query_tiles: self.query_tiles.without_buffers(),
            kv_cells: self.kv_cells.without_buffers(),
            token_key_ranges: self.token_key_ranges.without_buffers(),
            key_splits: self.key_splits.without_buffers(),
            output: self.output.without_buffers(),
            ..self
        }
    }
}

impl WithoutBuffers for AttentionHeadNormalization {
    fn without_buffers(self) -> Self {
        Self {
            input_rows: self.input_rows.without_buffers(),
            scale: self.scale.without_buffers(),
            output_rows: self.output_rows.without_buffers(),
            ..self
        }
    }
}

impl<TCount> WithoutBuffers for AttentionKeySplits<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            partial_weighted_values: self.partial_weighted_values.without_buffers(),
            partial_score_maxima: self.partial_score_maxima.without_buffers(),
            partial_weight_sums: self.partial_weight_sums.without_buffers(),
            fold_counters: self.fold_counters.without_buffers(),
            token_key_split_offsets: self.token_key_split_offsets.without_buffers(),
            ..self
        }
    }
}

impl<TCount> WithoutBuffers for CalibrationKernelLaunch<TCount> {
    fn without_buffers(self) -> Self {
        match self {
            Self::AccumulateGram(item_0) => Self::AccumulateGram(item_0.without_buffers()),
            Self::AccumulateRunningAbsoluteMaximum(item_0) => {
                Self::AccumulateRunningAbsoluteMaximum(item_0.without_buffers())
            }
            Self::Scatter(item_0) => Self::Scatter(item_0.without_buffers()),
        }
    }
}

impl<TCount> WithoutBuffers for CausalConvolveChannels<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            inputs: self.inputs.without_buffers(),
            channel_kernels: self.channel_kernels.without_buffers(),
            sequences: self.sequences.without_buffers(),
            token_chunks: self.token_chunks.without_buffers(),
            states: self.states.without_buffers(),
            outputs: self.outputs.without_buffers(),
            ..self
        }
    }
}

impl<TCount> WithoutBuffers for CombineExpertOutputs<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            token_expert_routing_weights: self.token_expert_routing_weights.without_buffers(),
            assignment_grouped_row_indices: self.assignment_grouped_row_indices.without_buffers(),
            expert_output_rows: self.expert_output_rows.without_buffers(),
            output_rows: self.output_rows.without_buffers(),
            ..self
        }
    }
}

impl WithoutBuffers for ConvolutionStates {
    fn without_buffers(self) -> Self {
        Self {
            fragments: self.fragments.without_buffers(),
            ..self
        }
    }
}

impl<TCount> WithoutBuffers for ConvolveChannelsAndDeriveTokenGates<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            convolution: self.convolution.without_buffers(),
            token_gates: self.token_gates.without_buffers(),
        }
    }
}

impl WithoutBuffers for DeltaRuleChunkCoefficients {
    fn without_buffers(self) -> Self {
        Self {
            key_coefficients: self.key_coefficients.without_buffers(),
            query_coefficients: self.query_coefficients.without_buffers(),
            decays_to_chunk_end: self.decays_to_chunk_end.without_buffers(),
            decays_since_chunk_start: self.decays_since_chunk_start.without_buffers(),
        }
    }
}

impl WithoutBuffers for DeltaRuleDecayParameters {
    fn without_buffers(self) -> Self {
        Self {
            decay_rates: self.decay_rates.without_buffers(),
            dt_biases: self.dt_biases.without_buffers(),
        }
    }
}

impl WithoutBuffers for DeltaRuleStates {
    fn without_buffers(self) -> Self {
        Self {
            fragments: self.fragments.without_buffers(),
            ..self
        }
    }
}

impl WithoutBuffers for DeltaRuleTokenGateInputs {
    fn without_buffers(self) -> Self {
        Self {
            decay_inputs: self.decay_inputs.without_buffers(),
            beta_inputs: self.beta_inputs.without_buffers(),
        }
    }
}

impl<TCount> WithoutBuffers for DeltaRuleTokenInputs<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            queries: self.queries.without_buffers(),
            keys: self.keys.without_buffers(),
            values: self.values.without_buffers(),
            token_gates: self.token_gates.without_buffers(),
            token_positions: self.token_positions.without_buffers(),
            ..self
        }
    }
}

impl<TCount> WithoutBuffers for DeriveDeltaRuleInputs<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            convolution_and_token_gates: self.convolution_and_token_gates.without_buffers(),
            head_normalization_and_chunk_coefficients: self
                .head_normalization_and_chunk_coefficients
                .without_buffers(),
        }
    }
}

impl<TCount> WithoutBuffers for DeriveDeltaRuleTokenGates<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            gate_inputs: self.gate_inputs.without_buffers(),
            decay_parameters: self.decay_parameters.without_buffers(),
            token_gates: self.token_gates.without_buffers(),
            ..self
        }
    }
}

impl<TCount> WithoutBuffers for DeriveRotaryCosinesAndSines<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            positions: self.positions.without_buffers(),
            inverse_frequencies: self.inverse_frequencies.without_buffers(),
            rotary_cosines: self.rotary_cosines.without_buffers(),
            rotary_sines: self.rotary_sines.without_buffers(),
            ..self
        }
    }
}

impl WithoutBuffers for ExpertTiles {
    fn without_buffers(self) -> Self {
        Self {
            experts: self.experts.without_buffers(),
            first_rows: self.first_rows.without_buffers(),
            row_counts: self.row_counts.without_buffers(),
            count: self.count.without_buffers(),
        }
    }
}

impl<TCount> WithoutBuffers for Fp8E4m3LinearRows<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            input_rows: self.input_rows.without_buffers(),
            weight: self.weight.without_buffers(),
            output_rows: self.output_rows.without_buffers(),
            ..self
        }
    }
}

impl<TCount> WithoutBuffers for Fp8E4m3SplitOutputLinearRows<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            input_rows: self.input_rows.without_buffers(),
            weight: self.weight.without_buffers(),
            output_segments: self.output_segments.without_buffers(),
            ..self
        }
    }
}

impl WithoutBuffers for Fp8E4m3TokenRows {
    fn without_buffers(self) -> Self {
        Self {
            code_rows: self.code_rows.without_buffers(),
            token_scales: self.token_scales.without_buffers(),
        }
    }
}

impl WithoutBuffers for Fp8E4m3Weight {
    fn without_buffers(self) -> Self {
        Self {
            code_rows: self.code_rows.without_buffers(),
            output_channel_scales: self.output_channel_scales.without_buffers(),
        }
    }
}

impl<TCount> WithoutBuffers for GatedDeltaRuleHeads<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            token_inputs: self.token_inputs.without_buffers(),
            chunk_coefficients: self.chunk_coefficients.without_buffers(),
            sequences: self.sequences.without_buffers(),
            states: self.states.without_buffers(),
            outputs: self.outputs.without_buffers(),
        }
    }
}

impl<TCount> WithoutBuffers for GatedRmsNormRows<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            input_rows: self.input_rows.without_buffers(),
            gate_rows: self.gate_rows.without_buffers(),
            scale: self.scale.without_buffers(),
            output_rows: self.output_rows.without_buffers(),
            ..self
        }
    }
}

impl<TCount> WithoutBuffers for GatherEmbeddingRows<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            embedding_rows: self.embedding_rows.without_buffers(),
            token_ids: self.token_ids.without_buffers(),
            gathered_rows: self.gathered_rows.without_buffers(),
            ..self
        }
    }
}

impl<TCount> WithoutBuffers for GroupExpertAssignments<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            token_experts: self.token_experts.without_buffers(),
            grouped_row_token_indices: self.grouped_row_token_indices.without_buffers(),
            assignment_grouped_row_indices: self.assignment_grouped_row_indices.without_buffers(),
            expert_tiles: self.expert_tiles.without_buffers(),
            ..self
        }
    }
}

impl<TCount> WithoutBuffers for KernelLaunch<TCount> {
    fn without_buffers(self) -> Self {
        match self {
            Self::AddRmsNormAndQuantizeRows(item_0) => {
                Self::AddRmsNormAndQuantizeRows(item_0.without_buffers())
            }
            Self::AddRmsNormRows(item_0) => Self::AddRmsNormRows(item_0.without_buffers()),
            Self::AttendHeads(item_0) => Self::AttendHeads(item_0.without_buffers()),
            Self::Calibration(item_0) => Self::Calibration(item_0.without_buffers()),
            Self::CombineExpertOutputs(item_0) => {
                Self::CombineExpertOutputs(item_0.without_buffers())
            }
            Self::DeriveRotaryCosinesAndSines(item_0) => {
                Self::DeriveRotaryCosinesAndSines(item_0.without_buffers())
            }
            Self::F32AffineRows(item_0) => Self::F32AffineRows(item_0.without_buffers()),
            Self::F32LayerNormRows(item_0) => Self::F32LayerNormRows(item_0.without_buffers()),
            Self::F32WeightLogitRows(item_0) => Self::F32WeightLogitRows(item_0.without_buffers()),
            Self::PairedFp8E4m3AndBf16Projections(item_0) => {
                Self::PairedFp8E4m3AndBf16Projections(item_0.without_buffers())
            }
            Self::Fp8E4m3LinearRows(item_0) => Self::Fp8E4m3LinearRows(item_0.without_buffers()),
            Self::Fp8E4m3SplitOutputLinearRows(item_0) => {
                Self::Fp8E4m3SplitOutputLinearRows(item_0.without_buffers())
            }
            Self::GatedDeltaRuleHeads(item_0) => {
                Self::GatedDeltaRuleHeads(item_0.without_buffers())
            }
            Self::GatedRmsNormRows(item_0) => Self::GatedRmsNormRows(item_0.without_buffers()),
            Self::GatherEmbeddingRows(item_0) => {
                Self::GatherEmbeddingRows(item_0.without_buffers())
            }
            Self::GatherF32EmbeddingRows(item_0) => {
                Self::GatherF32EmbeddingRows(item_0.without_buffers())
            }
            Self::GroupExpertAssignments(item_0) => {
                Self::GroupExpertAssignments(item_0.without_buffers())
            }
            Self::LayerNormRows(item_0) => Self::LayerNormRows(item_0.without_buffers()),
            Self::LinearRows(item_0) => Self::LinearRows(item_0.without_buffers()),
            Self::LogitRows(item_0) => Self::LogitRows(item_0.without_buffers()),
            Self::LowRankUpdatedLinearRows(item_0) => {
                Self::LowRankUpdatedLinearRows(item_0.without_buffers())
            }
            Self::NormalizeAndRotateAttentionHeads(item_0) => {
                Self::NormalizeAndRotateAttentionHeads(item_0.without_buffers())
            }
            Self::Nvfp4ExpertLinearRows(item_0) => {
                Self::Nvfp4ExpertLinearRows(item_0.without_buffers())
            }
            Self::Nvfp4LinearRows(item_0) => Self::Nvfp4LinearRows(item_0.without_buffers()),
            Self::QuantizeFp8E4m3TokenRows(item_0) => {
                Self::QuantizeFp8E4m3TokenRows(item_0.without_buffers())
            }
            Self::SwigluAndQuantizeNvfp4GroupedRows(item_0) => {
                Self::SwigluAndQuantizeNvfp4GroupedRows(item_0.without_buffers())
            }
            Self::QuantizeNvfp4TokenRows(item_0) => {
                Self::QuantizeNvfp4TokenRows(item_0.without_buffers())
            }
            Self::RmsNormRows(item_0) => Self::RmsNormRows(item_0.without_buffers()),
            Self::SplitOutputLinearRows(item_0) => {
                Self::SplitOutputLinearRows(item_0.without_buffers())
            }
            Self::RouteTokens(item_0) => Self::RouteTokens(item_0.without_buffers()),
            Self::SigmoidGateElements(item_0) => {
                Self::SigmoidGateElements(item_0.without_buffers())
            }
            Self::SwigluAndQuantizeNvfp4Rows(item_0) => {
                Self::SwigluAndQuantizeNvfp4Rows(item_0.without_buffers())
            }
            Self::SwigluRows(item_0) => Self::SwigluRows(item_0.without_buffers()),
            Self::WriteKvCells(item_0) => Self::WriteKvCells(item_0.without_buffers()),
        }
    }
}

impl WithoutBuffers for KvCacheElement {
    fn without_buffers(self) -> Self {
        match self {
            Self::Bf16 => Self::Bf16,
            Self::Fp8E4m3(item_0) => Self::Fp8E4m3(item_0.without_buffers()),
        }
    }
}

impl WithoutBuffers for KvCells {
    fn without_buffers(self) -> Self {
        Self {
            key_cells: self.key_cells.without_buffers(),
            value_cells: self.value_cells.without_buffers(),
            element: self.element.without_buffers(),
            ..self
        }
    }
}

impl<TCount> WithoutBuffers for LayerNormRows<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            input_rows: self.input_rows.without_buffers(),
            weight: self.weight.without_buffers(),
            bias: self.bias.without_buffers(),
            output_rows: self.output_rows.without_buffers(),
            ..self
        }
    }
}

impl<TCount> WithoutBuffers for LinearRows<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            input_rows: self.input_rows.without_buffers(),
            weight: self.weight.without_buffers(),
            output_rows: self.output_rows.without_buffers(),
            ..self
        }
    }
}

impl<TCount> WithoutBuffers for LowRankUpdatedLinearRows<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            linear_rows: self.linear_rows.without_buffers(),
            low_rank_rows: self.low_rank_rows.without_buffers(),
            up_weight: self.up_weight.without_buffers(),
            ..self
        }
    }
}

impl<TCount> WithoutBuffers for NormalizeAndRotateAttentionHeads<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            query_heads: self.query_heads.without_buffers(),
            key_heads: self.key_heads.without_buffers(),
            rotary_cosines: self.rotary_cosines.without_buffers(),
            rotary_sines: self.rotary_sines.without_buffers(),
            ..self
        }
    }
}

impl<TCount> WithoutBuffers for NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            query_columns: self.query_columns.without_buffers(),
            token_gates: self.token_gates.without_buffers(),
            token_positions: self.token_positions.without_buffers(),
            sequences: self.sequences.without_buffers(),
            chunks: self.chunks.without_buffers(),
            states: self.states.without_buffers(),
            normalized_queries: self.normalized_queries.without_buffers(),
            normalized_keys: self.normalized_keys.without_buffers(),
            chunk_coefficients: self.chunk_coefficients.without_buffers(),
            ..self
        }
    }
}

impl WithoutBuffers for NormalizedRowsQuantization {
    fn without_buffers(self) -> Self {
        match self {
            Self::Fp8E4m3(item_0) => Self::Fp8E4m3(item_0.without_buffers()),
            Self::Nvfp4 {
                input_global_scale,
                quantized_rows,
                row_bytes,
            } => Self::Nvfp4 {
                input_global_scale: input_global_scale.without_buffers(),
                quantized_rows: quantized_rows.without_buffers(),
                row_bytes,
            },
        }
    }
}

impl<TCount> WithoutBuffers for Nvfp4ExpertInputRows<TCount> {
    fn without_buffers(self) -> Self {
        match self {
            Self::GroupedRows(item_0) => Self::GroupedRows(item_0.without_buffers()),
            Self::TokenRows {
                token_rows,
                token_count,
                grouped_row_token_indices,
            } => Self::TokenRows {
                token_rows: token_rows.without_buffers(),
                token_count,
                grouped_row_token_indices: grouped_row_token_indices.without_buffers(),
            },
        }
    }
}

impl<TCount> WithoutBuffers for Nvfp4ExpertLinearRows<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            input_rows: self.input_rows.without_buffers(),
            weights: self.weights.without_buffers(),
            expert_tiles: self.expert_tiles.without_buffers(),
            output_rows: self.output_rows.without_buffers(),
            ..self
        }
    }
}

impl WithoutBuffers for Nvfp4ExpertWeights {
    fn without_buffers(self) -> Self {
        Self {
            packed_rows: self.packed_rows.without_buffers(),
            block_scale_rows: self.block_scale_rows.without_buffers(),
            accumulator_scales: self.accumulator_scales.without_buffers(),
            ..self
        }
    }
}

impl<TCount> WithoutBuffers for Nvfp4LinearRows<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            input_rows: self.input_rows.without_buffers(),
            weight: self.weight.without_buffers(),
            accumulator_scales: self.accumulator_scales.without_buffers(),
            output_rows: self.output_rows.without_buffers(),
            ..self
        }
    }
}

impl WithoutBuffers for Nvfp4QuantizedRows {
    fn without_buffers(self) -> Self {
        Self {
            packed_code_rows: self.packed_code_rows.without_buffers(),
            block_scale_rows: self.block_scale_rows.without_buffers(),
        }
    }
}

impl WithoutBuffers for Nvfp4Weight {
    fn without_buffers(self) -> Self {
        Self {
            packed_rows: self.packed_rows.without_buffers(),
            block_scale_rows: self.block_scale_rows.without_buffers(),
        }
    }
}

impl WithoutBuffers for PairedBf16Projection {
    fn without_buffers(self) -> Self {
        Self {
            input_rows: self.input_rows.without_buffers(),
            weight: self.weight.without_buffers(),
            output_rows: self.output_rows.without_buffers(),
            ..self
        }
    }
}

impl<TCount> WithoutBuffers for PairedFp8E4m3AndBf16Projections<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            fp8_e4m3: self.fp8_e4m3.without_buffers(),
            bf16: self.bf16.without_buffers(),
        }
    }
}

impl WithoutBuffers for ProjectionOutputSegment {
    fn without_buffers(self) -> Self {
        Self {
            output_rows: self.output_rows.without_buffers(),
            ..self
        }
    }
}

impl WithoutBuffers for ProjectionOutputSegments {
    fn without_buffers(self) -> Self {
        match self {
            Self::Two(item_0) => Self::Two(item_0.without_buffers()),
            Self::Four(item_0) => Self::Four(item_0.without_buffers()),
        }
    }
}

impl<TCount> WithoutBuffers for QuantizeFp8E4m3TokenRows<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            input_rows: self.input_rows.without_buffers(),
            quantized_rows: self.quantized_rows.without_buffers(),
            ..self
        }
    }
}

impl<TCount> WithoutBuffers for QuantizeNvfp4TokenRows<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            input_rows: self.input_rows.without_buffers(),
            input_global_scale: self.input_global_scale.without_buffers(),
            quantized_rows: self.quantized_rows.without_buffers(),
            ..self
        }
    }
}

impl WithoutBuffers for RecurrentStateFragments {
    fn without_buffers(self) -> Self {
        Self {
            addresses: self.addresses.without_buffers(),
            ..self
        }
    }
}

impl<TCount> WithoutBuffers for RmsNormRows<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            input_rows: self.input_rows.without_buffers(),
            scale: self.scale.without_buffers(),
            output_rows: self.output_rows.without_buffers(),
            ..self
        }
    }
}

impl<TCount> WithoutBuffers for RouteTokens<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            router_logits: self.router_logits.without_buffers(),
            shared_expert_gate_logits: self.shared_expert_gate_logits.without_buffers(),
            token_experts: self.token_experts.without_buffers(),
            token_expert_routing_weights: self.token_expert_routing_weights.without_buffers(),
            ..self
        }
    }
}

impl<TCount> WithoutBuffers for ScatterRows<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            rows: self.rows.without_buffers(),
            destination_row_indices: self.destination_row_indices.without_buffers(),
            destination_rows: self.destination_rows.without_buffers(),
            ..self
        }
    }
}

impl<TCount> WithoutBuffers for SegmentChunks<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            chunks: self.chunks.without_buffers(),
            ..self
        }
    }
}

impl<TCount> WithoutBuffers for SigmoidGateElements<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            values: self.values.without_buffers(),
            gates: self.gates.without_buffers(),
            output: self.output.without_buffers(),
            ..self
        }
    }
}

impl<TCount> WithoutBuffers for SlottedSequences<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            token_starts: self.token_starts.without_buffers(),
            token_counts: self.token_counts.without_buffers(),
            sequence_slots: self.sequence_slots.without_buffers(),
            ..self
        }
    }
}

impl<TCount> WithoutBuffers for SplitOutputLinearRows<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            input_rows: self.input_rows.without_buffers(),
            weight: self.weight.without_buffers(),
            output_segments: self.output_segments.without_buffers(),
            ..self
        }
    }
}

impl WithoutBuffers for StaticKvCacheScales {
    fn without_buffers(self) -> Self {
        Self {
            key_scale: self.key_scale.without_buffers(),
            value_scale: self.value_scale.without_buffers(),
        }
    }
}

impl<TCount> WithoutBuffers for SwigluAndQuantizeNvfp4GroupedRows<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            gate: self.gate.without_buffers(),
            up: self.up.without_buffers(),
            expert_down_input_global_scales: self.expert_down_input_global_scales.without_buffers(),
            expert_tiles: self.expert_tiles.without_buffers(),
            quantized_rows: self.quantized_rows.without_buffers(),
            ..self
        }
    }
}

impl<TCount> WithoutBuffers for SwigluAndQuantizeNvfp4Rows<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            gate: self.gate.without_buffers(),
            up: self.up.without_buffers(),
            input_global_scale: self.input_global_scale.without_buffers(),
            quantized_rows: self.quantized_rows.without_buffers(),
            ..self
        }
    }
}

impl<TCount> WithoutBuffers for SwigluRows<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            gate: self.gate.without_buffers(),
            up: self.up.without_buffers(),
            output_rows: self.output_rows.without_buffers(),
            ..self
        }
    }
}

impl<TCount> WithoutBuffers for TokenKeyRanges<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            page_table: self.page_table.without_buffers(),
            token_page_table_offsets: self.token_page_table_offsets.without_buffers(),
            token_positions: self.token_positions.without_buffers(),
            ..self
        }
    }
}

impl WithoutBuffers for TokenRowColumns {
    fn without_buffers(self) -> Self {
        Self {
            rows: self.rows.without_buffers(),
            ..self
        }
    }
}

impl<TCount> WithoutBuffers for WriteKvCells<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            new_keys: self.new_keys.without_buffers(),
            new_values: self.new_values.without_buffers(),
            kv_cells: self.kv_cells.without_buffers(),
            token_key_ranges: self.token_key_ranges.without_buffers(),
            ..self
        }
    }
}
