use std::num::NonZeroU32;

use mist_backend::recurrent_state_snapshot_save::RecurrentStateSnapshotSave;

use crate::cuda_step_plan_error::CudaStepPlanError;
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
    pub delta_rule_chunk_count: NonZeroU32,
    pub convolution_token_chunk_count: NonZeroU32,
    pub attention_key_split_thread_blocks_per_token: NonZeroU32,
    pub logit_readouts: Vec<RoundReadout>,
    pub hidden_state_readouts: Vec<RoundReadout>,
    pub mid_segment_snapshot_saves: Vec<&'step RecurrentStateSnapshotSave>,
}

impl<'plan, 'step> RoundBatch<'plan, 'step> {
    /// # Errors
    ///
    /// Returns [`CudaStepPlanError::RoundWithoutTokens`] when no sequence has tokens in the round.
    pub fn new(
        StepPlan { sequences }: &'plan StepPlan<'step>,
        round_index: usize,
        attention_key_split_record_capacity: NonZeroU32,
    ) -> Result<Self, CudaStepPlanError> {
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
            mid_segment_snapshot_saves,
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

        let nonzero_count = |count: u32| {
            NonZeroU32::new(count).ok_or(CudaStepPlanError::RoundWithoutTokens { round_index })
        };

        u32::try_from(segments.len())
            .map_err(CudaStepPlanError::RoundSequenceCountExceedsU32)
            .and_then(nonzero_count)
            .and_then(|sequence_count| {
                u32::try_from(metadata.attention_query_tiles.len())
                    .map_err(CudaStepPlanError::RoundAttentionQueryTileCountExceedsU32)
                    .and_then(nonzero_count)
                    .and_then(|attention_query_tile_count| {
                        u32::try_from(metadata.delta_rule_chunks.len())
                            .map_err(CudaStepPlanError::RoundDeltaRuleChunkCountExceedsU32)
                            .and_then(nonzero_count)
                            .and_then(|delta_rule_chunk_count| {
                                u32::try_from(metadata.convolution_token_chunks.len())
                                    .map_err(
                                        CudaStepPlanError::RoundConvolutionTokenChunkCountExceedsU32,
                                    )
                                    .and_then(nonzero_count)
                                    .and_then(|convolution_token_chunk_count| {
                                        nonzero_count(token_count).map(|token_count| Self {
                                            segments,
                                            metadata,
                                            token_count,
                                            sequence_count,
                                            attention_query_tile_count,
                                            delta_rule_chunk_count,
                                            convolution_token_chunk_count,
                                            attention_key_split_thread_blocks_per_token,
                                            logit_readouts,
                                            hidden_state_readouts,
                                            mid_segment_snapshot_saves,
                                        })
                                    })
                            })
                    })
            })
    }
}
