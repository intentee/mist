use std::iter;
use std::num::NonZeroU32;

use mist_cuda_gated_delta_rule_kernels::causal_convolve_channels::CausalConvolveChannels;
use mist_cuda_gated_delta_rule_kernels::normalize_delta_rule_heads_and_derive_chunk_coefficients::NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients;
use mist_qwen4_checkpoint_schema::constants::PLE_NGRAM_HEAD_COUNT;

use crate::readout_destination::ReadoutDestination;
use crate::readout_target::ReadoutTarget;
use crate::round_readout_kind::RoundReadoutKind;
use crate::selected_readout_destination::SelectedReadoutDestination;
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
    pub token_slots: Vec<u32>,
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
    pub selected_readout_row_indices: Vec<u32>,
    pub selected_readout_destinations: Vec<SelectedReadoutDestination>,
    pub selected_logit_union_token_ids: Vec<u32>,
    pub defer_history_commit: bool,
    pub pre_round_prev_two_tokens: Vec<[u32; 2]>,
}

impl PreparedRound {
    /// Pads an identity decode or uniform speculative-verify round up to `sequence_bucket_size`
    /// using `dummy_slot` and `dummy_kv_page` so fixed bucketed CUDA graphs can replay without recapture.
    /// Leaves `readout_destinations` unchanged so only real sequences are read back.
    pub fn pad_for_graph_bucket(
        &mut self,
        sequence_bucket_size: NonZeroU32,
        tokens_per_sequence: NonZeroU32,
        defer_history_commit: bool,
        dummy_slot: u32,
        dummy_kv_page: u32,
    ) -> bool {
        let actual_sequences = self.sequence_count.get();
        let target_sequences = sequence_bucket_size.get();
        if target_sequences <= actual_sequences {
            return false;
        }

        let per_seq = tokens_per_sequence.get();
        let dummy_pt_offset = u32::try_from(self.page_tables.len()).unwrap_or(0);
        self.page_tables.push(dummy_kv_page);

        for padded_seq in actual_sequences..target_sequences {
            let seq_token_start = padded_seq.saturating_mul(per_seq);
            for offset in 0..per_seq {
                let padded_token = seq_token_start.saturating_add(offset);
                self.token_ids.push(0);
                self.token_slots.push(dummy_slot);
                self.token_positions.push(offset);
                self.token_page_table_offsets.push(dummy_pt_offset);
                self.ple_row_ids.push([0; PLE_NGRAM_HEAD_COUNT]);
                self.readout_row_indices.push(padded_token);
            }
            self.sequence_slots.push(dummy_slot);
            self.sequence_token_starts.push(seq_token_start);
            if defer_history_commit {
                self.prefill_sequence_token_starts.push(seq_token_start);
            }
            self.sequence_token_counts.push(per_seq);
            self.sequence_past_lengths.push(0);
            self.sequence_page_table_offsets.push(dummy_pt_offset);

            for chunk in CausalConvolveChannels::token_chunks_of_segment(padded_seq, per_seq) {
                self.conv_token_chunks
                    .extend_from_slice(&chunk.to_device_words());
            }
            for chunk in NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients::chunks_of_segment(
                padded_seq, 0, per_seq,
            ) {
                self.delta_rule_chunks
                    .extend_from_slice(&chunk.to_device_words());
            }
        }

        self.token_count = sequence_bucket_size
            .checked_mul(tokens_per_sequence)
            .unwrap_or(sequence_bucket_size);
        self.sequence_count = sequence_bucket_size;
        self.decode_sequence_count = if defer_history_commit {
            0
        } else {
            sequence_bucket_size.get()
        };
        self.conv_chunk_count = sequence_bucket_size;
        self.delta_rule_chunk_count = sequence_bucket_size;
        true
    }

    /// Pads a single-token-per-sequence MTP draft round up to `bucket_size` using `dummy_slot`
    /// and `dummy_kv_page` for CUDA graph replay, leaving `readout_destinations` unchanged.
    pub fn pad_for_mtp_draft_bucket(
        &mut self,
        bucket_size: NonZeroU32,
        dummy_slot: u32,
        dummy_kv_page: u32,
    ) {
        let actual = self.token_count.get();
        let target = bucket_size.get();
        if target <= actual {
            return;
        }

        let dummy_pt_offset = u32::try_from(self.page_tables.len()).unwrap_or(0);
        self.page_tables.push(dummy_kv_page);

        for padded_index in actual..target {
            self.token_ids.push(0);
            self.token_slots.push(dummy_slot);
            self.token_positions.push(0);
            self.token_page_table_offsets.push(dummy_pt_offset);
            self.sequence_slots.push(dummy_slot);
            self.sequence_token_starts.push(padded_index);
            self.sequence_token_counts.push(1);
            self.sequence_past_lengths.push(0);
            self.sequence_page_table_offsets.push(dummy_pt_offset);
            self.readout_row_indices.push(padded_index);
        }

        self.token_count = bucket_size;
        self.sequence_count = bucket_size;
    }

    /// Pads variable-length initial-step sequence metadata and sampling configs up to `bucket_size`
    /// with `dummy_slot` and `dummy_kv_page` for downstream GPU-chained `d2..=d_K` replay without
    /// altering the initial step's `token_count`, `sequence_count`, or `readout_row_indices`.
    pub fn pad_mtp_chain_initial_step_tail_metadata(
        &mut self,
        bucket_size: NonZeroU32,
        dummy_slot: u32,
        dummy_kv_page: u32,
    ) {
        let actual = self.sequence_count.get();
        let target = bucket_size.get();
        if target <= actual {
            return;
        }

        let dummy_pt_offset = u32::try_from(self.page_tables.len()).unwrap_or(0);
        self.page_tables.push(dummy_kv_page);

        for _ in actual..target {
            self.sequence_slots.push(dummy_slot);
            self.sequence_token_starts.push(0);
            self.sequence_token_counts.push(0);
            self.sequence_past_lengths.push(0);
            self.sequence_page_table_offsets.push(dummy_pt_offset);
            self.readout_row_indices.push(0);
            self.readout_destinations.push(ReadoutDestination {
                step_sequence_index: 0,
                target: ReadoutTarget::HighestLogit,
            });
        }
    }

    /// Pads variable-length initial-step tokens up to `token_bucket` with `dummy_slot` for
    /// graphed `d1` execution without altering real sequence counts or readout destinations.
    pub fn pad_mtp_chain_initial_step_tokens(&mut self, token_bucket: NonZeroU32, dummy_slot: u32) {
        let target = token_bucket.get() as usize;
        if target <= self.token_ids.len() {
            return;
        }
        let extra = target.saturating_sub(self.token_ids.len());
        self.token_ids.extend(iter::repeat_n(0_u32, extra));
        self.token_slots.extend(iter::repeat_n(dummy_slot, extra));
        self.token_positions.extend(iter::repeat_n(0_u32, extra));
        self.token_count = token_bucket;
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

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use mist_qwen4_checkpoint_schema::constants::PLE_NGRAM_HEAD_COUNT;

    use super::PreparedRound;
    use crate::round_readout_kind::RoundReadoutKind;

    #[test]
    fn pad_for_graph_bucket_pads_deferred_verify_rounds_to_target_sequence_bucket() {
        let mut round = PreparedRound {
            slot_fragment_bindings: Vec::new(),
            preparations: Vec::new(),
            snapshot_saves: Vec::new(),
            token_count: NonZeroU32::new(4).unwrap(),
            sequence_count: NonZeroU32::new(2).unwrap(),
            decode_sequence_count: 0,
            conv_chunk_count: NonZeroU32::new(2).unwrap(),
            delta_rule_chunk_count: NonZeroU32::new(2).unwrap(),
            token_ids: vec![1, 2, 3, 4],
            token_slots: vec![0, 0, 1, 1],
            token_positions: vec![0, 1, 0, 1],
            token_page_table_offsets: vec![0, 0, 1, 1],
            page_tables: vec![10, 11],
            sequence_slots: vec![0, 1],
            sequence_token_starts: vec![0, 2],
            prefill_sequence_token_starts: vec![0, 2],
            sequence_token_counts: vec![2, 2],
            sequence_past_lengths: vec![0, 0],
            sequence_page_table_offsets: vec![0, 1],
            conv_token_chunks: Vec::new(),
            delta_rule_chunks: Vec::new(),
            ple_row_ids: vec![[0; PLE_NGRAM_HEAD_COUNT]; 4],
            readout_row_indices: vec![0, 1, 2, 3],
            readout_destinations: Vec::new(),
            readout_kind: RoundReadoutKind::GpuSampled,
            selected_readout_row_indices: Vec::new(),
            selected_readout_destinations: Vec::new(),
            selected_logit_union_token_ids: Vec::new(),
            defer_history_commit: true,
            pre_round_prev_two_tokens: vec![[0, 0], [0, 0]],
        };

        assert!(round.pad_for_graph_bucket(
            NonZeroU32::new(4).unwrap(),
            NonZeroU32::new(2).unwrap(),
            true,
            99,
            77,
        ));
        assert_eq!(round.sequence_count.get(), 4);
        assert_eq!(round.token_count.get(), 8);
        assert_eq!(round.decode_sequence_count, 0);
        assert_eq!(round.prefill_sequence_token_starts, vec![0, 2, 4, 6]);
        assert_eq!(round.sequence_slots, vec![0, 1, 99, 99]);
    }
}
