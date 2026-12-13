use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_gated_delta_rule_kernels::delta_rule_chunk_coefficients::DeltaRuleChunkCoefficients;
use mist_cuda_gated_delta_rule_kernels::delta_rule_head_normalization::DeltaRuleHeadNormalization;
use mist_cuda_gated_delta_rule_kernels::delta_rule_states::DeltaRuleStates;
use mist_cuda_gated_delta_rule_kernels::delta_rule_token_inputs::DeltaRuleTokenInputs;
use mist_cuda_gated_delta_rule_kernels::gated_delta_rule_heads::GatedDeltaRuleHeads;
use mist_cuda_gated_delta_rule_kernels::mid_segment_snapshot_saves::MidSegmentSnapshotSaves;
use mist_cuda_gated_delta_rule_kernels::normalize_delta_rule_heads_and_derive_chunk_coefficients::NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients;
use mist_cuda_gated_delta_rule_kernels::recurrent_state_fragments::RecurrentStateFragments;
use mist_cuda_gated_delta_rule_kernels::segment_chunks::SegmentChunks;
use mist_cuda_gated_delta_rule_kernels::slotted_sequences::SlottedSequences;
use mist_cuda_kernel_buffer_argument_checks::token_row_columns::TokenRowColumns;

pub struct DeltaRuleLaunchShape {
    pub placeholder_buffer: CudaDeviceRegion,
    pub token_row_columns: TokenRowColumns,
    pub key_dimension: NonZeroU32,
    pub value_dimension: NonZeroU32,
}

impl DeltaRuleLaunchShape {
    #[must_use]
    pub const fn gated_delta_rule_heads(&self) -> GatedDeltaRuleHeads {
        GatedDeltaRuleHeads {
            token_inputs: DeltaRuleTokenInputs {
                queries: self.placeholder_buffer,
                keys: self.placeholder_buffer,
                values: self.token_row_columns,
                token_gates: self.placeholder_buffer,
                token_positions: self.placeholder_buffer,
                token_count: NonZeroU32::MIN,
            },
            chunk_coefficients: self.chunk_coefficients(),
            sequences: self.sequences(),
            states: self.states(),
            mid_segment_snapshot_saves: MidSegmentSnapshotSaves {
                sequence_snapshot_starts: self.placeholder_buffer,
                sequence_snapshot_counts: self.placeholder_buffer,
                snapshot_token_counts_in_segment: self.placeholder_buffer,
                fragment_addresses: self.placeholder_buffer,
                snapshot_capacity: NonZeroU32::MIN,
            },
            outputs: self.placeholder_buffer,
            defer_state_update: false,
        }
    }

    #[must_use]
    pub const fn normalize_delta_rule_heads_and_derive_chunk_coefficients(
        &self,
    ) -> NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients {
        NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients {
            query_columns: self.token_row_columns,
            first_key_column: 0,
            token_gates: self.placeholder_buffer,
            token_positions: self.placeholder_buffer,
            token_count: NonZeroU32::MIN,
            sequences: self.sequences(),
            chunks: SegmentChunks {
                chunks: self.placeholder_buffer,
                chunk_count: NonZeroU32::MIN,
            },
            states: self.states(),
            normalization: DeltaRuleHeadNormalization {
                epsilon: 1e-6,
                query_scale: 1.0,
            },
            normalized_queries: self.placeholder_buffer,
            normalized_keys: self.placeholder_buffer,
            chunk_coefficients: self.chunk_coefficients(),
            defer_state_update: false,
        }
    }

    const fn chunk_coefficients(&self) -> DeltaRuleChunkCoefficients {
        DeltaRuleChunkCoefficients {
            residual_weights: self.placeholder_buffer,
            query_coefficients: self.placeholder_buffer,
            decays_to_chunk_end: self.placeholder_buffer,
            decays_since_chunk_start: self.placeholder_buffer,
        }
    }

    const fn sequences(&self) -> SlottedSequences {
        SlottedSequences {
            token_starts: self.placeholder_buffer,
            token_counts: self.placeholder_buffer,
            sequence_slots: self.placeholder_buffer,
            sequence_count: NonZeroU32::MIN,
        }
    }

    const fn states(&self) -> DeltaRuleStates {
        DeltaRuleStates {
            fragments: RecurrentStateFragments {
                addresses: self.placeholder_buffer,
                sequence_slot_count: NonZeroU32::MIN,
                fragments_per_sequence_slot: NonZeroU32::MIN.saturating_add(2),
                first_fragment: 0,
            },
            first_open_chunk_rows_fragment: 1,
            first_open_chunk_keys_fragment: 2,
            value_head_count: NonZeroU32::MIN,
            query_key_head_count: NonZeroU32::MIN,
            key_dimension: self.key_dimension,
            value_dimension: self.value_dimension,
        }
    }
}
