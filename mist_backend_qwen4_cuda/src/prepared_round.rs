use std::num::NonZeroU32;

use mist_cuda_gated_delta_rule_kernels::causal_convolve_channels::CausalConvolveChannels;
use mist_cuda_gated_delta_rule_kernels::normalize_delta_rule_heads_and_derive_chunk_coefficients::NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients;
use mist_qwen4_checkpoint_schema::constants::PLE_NGRAM_HEAD_COUNT;

use crate::readout_destination::ReadoutDestination;
use crate::round_readout_kind::RoundReadoutKind;
use crate::slot_fragment_binding::SlotFragmentBinding;
use crate::slot_preparation::SlotPreparation;
use crate::snapshot_save_op::SnapshotSaveOp;

/// One executable sub-round of a [`mist_backend::backend_step::BackendStep`] ready for async H2D metadata upload and GPU launch.
#[derive(Debug)]
pub struct PreparedRound {
    pub slot_fragment_bindings: Vec<SlotFragmentBinding>,
    pub preparations: Vec<SlotPreparation>,
    pub snapshot_saves: Vec<SnapshotSaveOp>,
    pub token_count: NonZeroU32,
    pub sequence_count: NonZeroU32,
    pub decode_sequence_count: u32,
    pub conv_chunk_count: NonZeroU32,
    pub delta_rule_chunk_count: NonZeroU32,
    pub token_ids: Vec<u32>,
    pub token_positions: Vec<u32>,
    pub token_page_table_offsets: Vec<u32>,
    pub page_tables: Vec<u32>,
    pub sequence_slots: Vec<u32>,
    pub sequence_token_starts: Vec<u32>,
    pub prefill_sequence_token_starts: Vec<u32>,
    pub sequence_token_counts: Vec<u32>,
    pub sequence_past_lengths: Vec<u32>,
    pub sequence_page_table_offsets: Vec<u32>,
    pub conv_token_chunks: Vec<u32>,
    pub delta_rule_chunks: Vec<u32>,
    pub ple_row_ids: Vec<[u64; PLE_NGRAM_HEAD_COUNT]>,
    pub readout_row_indices: Vec<u32>,
    pub readout_destinations: Vec<ReadoutDestination>,
    pub readout_kind: RoundReadoutKind,
    pub defer_history_commit: bool,
    pub pre_round_prev_two_tokens: Vec<[u32; 2]>,
}

impl PreparedRound {
    /// Pads an identity decode round up to `bucket_size` using `dummy_slot` and `dummy_kv_page`
    /// so fixed bucketed CUDA graphs can replay without per-batch-size recapture.
    /// Leaves `readout_destinations` unchanged so only real sequences are read back.
    pub fn pad_for_decode_bucket(
        &mut self,
        bucket_size: NonZeroU32,
        dummy_slot: u32,
        dummy_kv_page: u32,
    ) -> bool {
        let actual = self.token_count.get();
        let target = bucket_size.get();
        if target <= actual {
            return false;
        }

        let dummy_pt_offset = u32::try_from(self.page_tables.len()).unwrap_or(0);
        self.page_tables.push(dummy_kv_page);

        for padded_index in actual..target {
            self.token_ids.push(0);
            self.token_positions.push(0);
            self.token_page_table_offsets.push(dummy_pt_offset);
            self.sequence_slots.push(dummy_slot);
            self.sequence_token_starts.push(padded_index);
            self.sequence_token_counts.push(1);
            self.sequence_past_lengths.push(0);
            self.sequence_page_table_offsets.push(dummy_pt_offset);
            self.ple_row_ids.push([0; PLE_NGRAM_HEAD_COUNT]);
            self.readout_row_indices.push(padded_index);

            for chunk in CausalConvolveChannels::token_chunks_of_segment(padded_index, 1) {
                self.conv_token_chunks
                    .extend_from_slice(&chunk.to_device_words());
            }
            for chunk in NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients::chunks_of_segment(
                padded_index,
                0,
                1,
            ) {
                self.delta_rule_chunks
                    .extend_from_slice(&chunk.to_device_words());
            }
        }

        self.token_count = bucket_size;
        self.sequence_count = bucket_size;
        self.decode_sequence_count = bucket_size.get();
        self.conv_chunk_count = bucket_size;
        self.delta_rule_chunk_count = bucket_size;
        true
    }

    /// Extends `token_ids` with zero padding up to `bucket_tokens` for piecewise mixed graph replay
    /// without altering `token_count` used by stateful attention and final readout kernels.
    pub fn pad_token_ids_for_piecewise_bucket(&mut self, bucket_tokens: NonZeroU32) {
        let target = bucket_tokens.get() as usize;
        if self.token_ids.len() < target {
            self.token_ids.resize(target, 0);
        }
    }
}
