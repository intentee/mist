use std::num::NonZeroU32;

use crate::batch_dimension::BatchDimension;
use crate::batch_dimension_count::BatchDimensionCount;
use crate::batch_dimension_expressions_error::BatchDimensionExpressionsError;
use crate::counts::Counts;
use crate::dependent_launch::DependentLaunch;
use crate::round_counts::RoundCounts;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReadoutProgramCounts {
    pub chunk_rows: NonZeroU32,
}

impl Counts for ReadoutProgramCounts {
    fn ensure_within(
        self,
        Self {
            chunk_rows: chunk_row_capacity,
        }: Self,
    ) -> Result<(), BatchDimensionExpressionsError> {
        BatchDimensionCount {
            dimension: BatchDimension::ReadoutProgramChunkRows,
            count: self.chunk_rows,
            capacity: chunk_row_capacity,
        }
        .ensure_within_capacity()
    }
}

impl RoundCounts for ReadoutProgramCounts {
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
