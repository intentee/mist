use std::num::NonZeroU32;

use crate::counts::Counts;
use crate::cuda_kernels_error::CudaKernelsError;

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
