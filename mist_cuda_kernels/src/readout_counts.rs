use std::num::NonZeroU32;

use crate::cuda_kernels_error::CudaKernelsError;
use crate::schedule_counts::ScheduleCounts;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReadoutCounts {
    pub tokens: NonZeroU32,
    pub readout_rows: NonZeroU32,
}

impl ScheduleCounts for ReadoutCounts {
    fn ensure_within(
        self,
        Self {
            tokens: token_capacity,
            readout_rows: readout_row_capacity,
        }: Self,
    ) -> Result<(), CudaKernelsError> {
        let Self {
            tokens: token_count,
            readout_rows: readout_row_count,
        } = self;

        if token_count > token_capacity {
            Err(CudaKernelsError::RoundTokensPastScheduleCapacity {
                token_count,
                token_capacity,
            })
        } else if readout_row_count > readout_row_capacity {
            Err(CudaKernelsError::ReadoutRowsPastScheduleCapacity {
                readout_row_count,
                readout_row_capacity,
            })
        } else {
            Ok(())
        }
    }
}
