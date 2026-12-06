use std::num::NonZeroU32;

use crate::counts::Counts;
use crate::cuda_kernels_error::CudaKernelsError;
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
    ) -> Result<(), CudaKernelsError> {
        let Self {
            chunk_rows: chunk_row_count,
        } = self;

        (chunk_row_count <= chunk_row_capacity).then_some(()).ok_or(
            CudaKernelsError::ReadoutProgramChunkRowsExceedChunkCapacity {
                chunk_row_count,
                chunk_row_capacity,
            },
        )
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
