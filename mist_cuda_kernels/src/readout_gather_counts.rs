use std::num::NonZeroU32;

use crate::counts::Counts;
use crate::cuda_kernels_error::CudaKernelsError;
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
    ) -> Result<(), CudaKernelsError> {
        let Self {
            final_hidden_state_rows: final_hidden_row_count,
            readout_rows: readout_row_count,
        } = self;

        if final_hidden_row_count > final_hidden_row_capacity {
            Err(
                CudaKernelsError::ReadoutGatherFinalHiddenRowsExceedStepCapacity {
                    final_hidden_row_count,
                    final_hidden_row_capacity,
                },
            )
        } else if readout_row_count > readout_row_capacity {
            Err(
                CudaKernelsError::ReadoutGatherReadoutRowsExceedStepCapacity {
                    readout_row_count,
                    readout_row_capacity,
                },
            )
        } else {
            Ok(())
        }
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
