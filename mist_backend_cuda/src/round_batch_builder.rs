use crate::planned_sequence::PlannedSequence;
use crate::readout_key::ReadoutKey;
use crate::readout_kind::ReadoutKind;
use crate::readout_request::ReadoutRequest;
use crate::round_metadata::RoundMetadata;
use crate::round_readout::RoundReadout;
use crate::round_segment::RoundSegment;
use crate::segment_token::SegmentToken;
use crate::sequence_segment::SequenceSegment;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RoundBatchBuilder {
    pub metadata: RoundMetadata,
    pub logit_readouts: Vec<RoundReadout>,
    pub hidden_state_readouts: Vec<RoundReadout>,
    pub token_count: u32,
    pub page_table_entry_count: u32,
}

impl RoundBatchBuilder {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            metadata: RoundMetadata {
                token_ids: Vec::new(),
                token_positions: Vec::new(),
                token_key_value_slots: Vec::new(),
                token_page_table_offsets: Vec::new(),
                readout_row_indices: Vec::new(),
                page_table: Vec::new(),
                sequence_token_starts: Vec::new(),
                sequence_token_counts: Vec::new(),
                sequence_state_slots: Vec::new(),
            },
            logit_readouts: Vec::new(),
            hidden_state_readouts: Vec::new(),
            token_count: 0,
            page_table_entry_count: 0,
        }
    }

    pub fn finish_readout_rows(&mut self) {
        self.metadata.readout_row_indices = self
            .logit_readouts
            .iter()
            .chain(&self.hidden_state_readouts)
            .map(|&RoundReadout { round_row, .. }| round_row)
            .collect();
    }

    pub fn push_segment(
        &mut self,
        &RoundSegment {
            sequence_index,
            planned:
                PlannedSequence {
                    scheduled,
                    kv_page_table_length,
                    readout_requests,
                    ..
                },
            segment:
                SequenceSegment {
                    first_new_token_offset,
                    token_count: segment_token_count,
                    tokens,
                    ..
                },
        }: &RoundSegment<'_, '_>,
    ) {
        for &SegmentToken {
            token_id,
            position,
            key_value_slot,
            ..
        } in tokens
        {
            self.metadata.token_ids.push(token_id);
            self.metadata.token_positions.push(position);
            self.metadata.token_key_value_slots.push(key_value_slot);
            self.metadata
                .token_page_table_offsets
                .push(self.page_table_entry_count);
        }

        for (
            request_index,
            &ReadoutRequest {
                new_token_offset,
                kind,
            },
        ) in readout_requests.iter().enumerate()
        {
            if let Some(offset_in_segment) = new_token_offset
                .checked_sub(*first_new_token_offset)
                .filter(|&offset_in_segment| offset_in_segment < *segment_token_count)
            {
                let readout = RoundReadout {
                    key: ReadoutKey {
                        sequence_index,
                        request_index,
                    },
                    round_row: self.token_count.saturating_add(offset_in_segment),
                };

                match kind {
                    ReadoutKind::FinalHiddenState => self.hidden_state_readouts.push(readout),
                    ReadoutKind::Logits => self.logit_readouts.push(readout),
                }
            }
        }

        self.metadata.page_table.extend(&scheduled.kv_page_table);
        self.metadata.sequence_token_starts.push(self.token_count);
        self.metadata
            .sequence_token_counts
            .push(*segment_token_count);
        self.metadata
            .sequence_state_slots
            .push(scheduled.state_slot);
        self.token_count = self.token_count.saturating_add(*segment_token_count);
        self.page_table_entry_count = self
            .page_table_entry_count
            .saturating_add(*kv_page_table_length);
    }
}
