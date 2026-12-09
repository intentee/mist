use std::num::NonZeroU32;

use crate::batch_dimension::BatchDimension;
use crate::batch_dimension_count::BatchDimensionCount;
use crate::batch_dimension_expressions_error::BatchDimensionExpressionsError;
use crate::counts::Counts;
use crate::dependent_launch::DependentLaunch;
use crate::round_counts::RoundCounts;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReadoutGatherCounts {
    pub final_hidden_state_rows: NonZeroU32,
    pub readout_rows: NonZeroU32,
}

impl Counts for ReadoutGatherCounts {
    fn ensure_within(
        self,
        Self {
            final_hidden_state_rows: final_hidden_row_capacity,
            readout_rows: readout_row_capacity,
        }: Self,
    ) -> Result<(), BatchDimensionExpressionsError> {
        let Self {
            final_hidden_state_rows: final_hidden_row_count,
            readout_rows: readout_row_count,
        } = self;

        BatchDimensionCount {
            dimension: BatchDimension::ReadoutGatherFinalHiddenRows,
            count: final_hidden_row_count,
            capacity: final_hidden_row_capacity,
        }
        .ensure_within_capacity()
        .and_then(|()| {
            BatchDimensionCount {
                dimension: BatchDimension::ReadoutGatherReadoutRows,
                count: readout_row_count,
                capacity: readout_row_capacity,
            }
            .ensure_within_capacity()
        })
    }
}

impl RoundCounts for ReadoutGatherCounts {
    type Counts = Self;

    fn of_counts(counts: Self) -> Self {
        counts
    }

    fn counts(&self) -> Self {
        *self
    }

    fn dependent_launch(&self) -> DependentLaunch {
        DependentLaunch::AtCompletion
    }
}
