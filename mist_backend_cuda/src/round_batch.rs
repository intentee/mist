use std::num::NonZeroU32;

use crate::cuda_backend_error::CudaBackendError;
use crate::round_batch_builder::RoundBatchBuilder;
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
    pub page_table_entry_count: NonZeroU32,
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
            metadata,
            logit_readouts,
            hidden_state_readouts,
            token_count,
            page_table_entry_count,
        } = builder;

        NonZeroU32::new(token_count)
            .zip(u32::try_from(segments.len()).ok().and_then(NonZeroU32::new))
            .zip(NonZeroU32::new(page_table_entry_count))
            .map(
                |((token_count, sequence_count), page_table_entry_count)| Self {
                    segments,
                    metadata,
                    token_count,
                    sequence_count,
                    page_table_entry_count,
                    logit_readouts,
                    hidden_state_readouts,
                },
            )
            .ok_or(CudaBackendError::RoundWithoutTokens { round_index })
    }
}
