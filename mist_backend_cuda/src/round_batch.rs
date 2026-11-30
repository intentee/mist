use std::num::NonZeroU32;

use crate::cuda_backend_error::CudaBackendError;
use crate::round_batch_builder::RoundBatchBuilder;
use crate::round_key_splits::RoundKeySplits;
use crate::round_metadata::RoundMetadata;
use crate::round_readout::RoundReadout;
use crate::round_segment::RoundSegment;
use crate::step_plan::StepPlan;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RoundBatch<'plan, 'step> {
    pub segments: Vec<RoundSegment<'plan, 'step>>,
    pub metadata: RoundMetadata,
    pub token_count: NonZeroU32,
    pub sequence_count: NonZeroU32,
    pub attention_query_tile_count: NonZeroU32,
    pub attention_key_split_thread_blocks_per_token: NonZeroU32,
    pub logit_readouts: Vec<RoundReadout>,
    pub hidden_state_readouts: Vec<RoundReadout>,
}

impl<'plan, 'step> RoundBatch<'plan, 'step> {
    /// # Errors
    ///
    /// Returns [`CudaBackendError::RoundWithoutTokens`] when no sequence has tokens in the round.
    pub fn new(
        StepPlan { sequences }: &'plan StepPlan<'step>,
        round_index: usize,
        attention_key_split_record_capacity: NonZeroU32,
    ) -> Result<Self, CudaBackendError> {
        let segments: Vec<RoundSegment<'plan, 'step>> = sequences
            .iter()
            .enumerate()
            .filter_map(|(sequence_index, planned)| {
                planned
                    .segments
                    .get(round_index)
                    .map(|segment| RoundSegment {
                        sequence_index,
                        planned,
                        segment,
                    })
            })
            .collect();
        let mut builder = RoundBatchBuilder::new();

        for segment in &segments {
            builder.push_segment(segment);
        }
        builder.finish_readout_rows();

        let RoundBatchBuilder {
            mut metadata,
            logit_readouts,
            hidden_state_readouts,
            token_count,
            ..
        } = builder;

        let RoundKeySplits {
            token_key_split_offsets,
            key_split_thread_blocks_per_token: attention_key_split_thread_blocks_per_token,
        } = RoundKeySplits::of_round(
            &metadata.token_positions,
            metadata.attention_query_tiles.len(),
            attention_key_split_record_capacity,
        );

        metadata.token_key_split_offsets = token_key_split_offsets;

        let round_without_tokens = CudaBackendError::RoundWithoutTokens { round_index };
        let attention_query_tile_count = u32::try_from(metadata.attention_query_tiles.len())
            .map_err(CudaBackendError::RoundAttentionQueryTileCountExceedsU32);

        u32::try_from(segments.len())
            .map_err(CudaBackendError::RoundSequenceCountExceedsU32)
            .and_then(|sequence_count| {
                attention_query_tile_count.and_then(|attention_query_tile_count| {
                    NonZeroU32::new(token_count)
                        .and_then(|token_count| {
                            NonZeroU32::new(sequence_count).and_then(|sequence_count| {
                                NonZeroU32::new(attention_query_tile_count).map(
                                    |attention_query_tile_count| Self {
                                        segments,
                                        metadata,
                                        token_count,
                                        sequence_count,
                                        attention_query_tile_count,
                                        attention_key_split_thread_blocks_per_token,
                                        logit_readouts,
                                        hidden_state_readouts,
                                    },
                                )
                            })
                        })
                        .ok_or(round_without_tokens)
                })
            })
    }
}
