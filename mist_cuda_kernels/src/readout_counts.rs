use std::num::NonZeroU32;

use crate::count_values::CountValues;
use crate::cuda_kernels_error::CudaKernelsError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReadoutCounts {
    pub final_hidden_rows: NonZeroU32,
    pub readout_rows: NonZeroU32,
}

impl CountValues for ReadoutCounts {
    fn ensure_within(
        self,
        Self {
            final_hidden_rows: final_hidden_row_capacity,
            readout_rows: readout_row_capacity,
        }: Self,
    ) -> Result<(), CudaKernelsError> {
        let Self {
            final_hidden_rows: final_hidden_row_count,
            readout_rows: readout_row_count,
        } = self;

        if final_hidden_row_count > final_hidden_row_capacity {
            Err(CudaKernelsError::ReadoutFinalHiddenRowsExceedStepCapacity {
                final_hidden_row_count,
                final_hidden_row_capacity,
            })
        } else if readout_row_count > readout_row_capacity {
            Err(CudaKernelsError::ReadoutRowsExceedStepCapacity {
                readout_row_count,
                readout_row_capacity,
            })
        } else {
            Ok(())
        }
    }
}
