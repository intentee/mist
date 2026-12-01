use mist_cuda_kernels::attend_heads::AttendHeads;
use mist_cuda_kernels::causal_convolve_channels::CausalConvolveChannels;
use mist_cuda_kernels::normalize_delta_rule_heads_and_derive_chunk_coefficients::NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients;

use crate::cuda_backend_error::CudaBackendError;
use crate::cuda_sequence_slot_tables::CudaSequenceSlotTables;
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
    pub highest_logit_readouts: Vec<RoundReadout>,
    pub hidden_state_readouts: Vec<RoundReadout>,
    pub token_count: u32,
}

impl RoundBatchBuilder {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            metadata: RoundMetadata {
                token_ids: Vec::new(),
                token_positions: Vec::new(),
                token_page_table_offsets: Vec::new(),
                readout_row_indices: Vec::new(),
                sequence_token_starts: Vec::new(),
                sequence_token_counts: Vec::new(),
                sequence_slots: Vec::new(),
                attention_query_tiles: Vec::new(),
                delta_rule_chunks: Vec::new(),
                convolution_token_chunks: Vec::new(),
                token_key_split_offsets: Vec::new(),
            },
            logit_readouts: Vec::new(),
            highest_logit_readouts: Vec::new(),
            hidden_state_readouts: Vec::new(),
            token_count: 0,
        }
    }

    pub fn finish_readout_rows(&mut self) {
        self.logit_readouts.append(&mut self.highest_logit_readouts);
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
                    sequence_slot_tables:
                        CudaSequenceSlotTables {
                            kv_page_table_offset,
                            ..
                        },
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
    ) -> Result<(), CudaBackendError> {
        for &SegmentToken {
            token_id, position, ..
        } in tokens
        {
            self.metadata.token_ids.push(token_id);
            self.metadata.token_positions.push(position);
            self.metadata
                .token_page_table_offsets
                .push(*kv_page_table_offset);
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
                    kind,
                };

                match kind {
                    ReadoutKind::FinalHiddenState => self.hidden_state_readouts.push(readout),
                    ReadoutKind::HighestVocabularyLogit => {
                        self.highest_logit_readouts.push(readout);
                    }
                    ReadoutKind::Logits => self.logit_readouts.push(readout),
                }
            }
        }

        let round_sequence = u32::try_from(self.metadata.sequence_token_starts.len())
            .map_err(CudaBackendError::RoundSequenceCountExceedsU32)?;

        self.metadata
            .delta_rule_chunks
            .extend(
                tokens
                    .first()
                    .into_iter()
                    .flat_map(|&SegmentToken { position, .. }| {
                        NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients::chunks_of_segment(
                            round_sequence,
                            position,
                            *segment_token_count,
                        )
                    }),
            );
        self.metadata.convolution_token_chunks.extend(
            CausalConvolveChannels::token_chunks_of_segment(round_sequence, *segment_token_count),
        );
        self.metadata.sequence_token_starts.push(self.token_count);
        self.metadata
            .sequence_token_counts
            .push(*segment_token_count);
        self.metadata.sequence_slots.push(scheduled.sequence_slot);
        self.metadata
            .attention_query_tiles
            .extend(AttendHeads::query_tiles_of_segment(
                self.token_count,
                tokens.iter().map(|&SegmentToken { position, .. }| position),
            ));
        self.token_count = self.token_count.saturating_add(*segment_token_count);

        Ok(())
    }
}
