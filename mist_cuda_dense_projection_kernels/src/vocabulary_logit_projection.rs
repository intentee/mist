use std::num::NonZeroU32;

use mist_cuda_cubin_kernel_launcher::fixed_launch_shape::FixedLaunchShape;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;

use crate::constants::VOCABULARY_LOGIT_ROWS_KIND;
use crate::dense_projection_buffer_argument::DenseProjectionBufferArgument;
use crate::dense_projection_kernel::DenseProjectionKernel;
use crate::dense_projection_kernels_error::DenseProjectionKernelsError;
use crate::linear_rows::LinearRows;

#[derive(Clone, Copy, Debug)]
pub struct VocabularyLogitProjection {
    pub rows: LinearRows,
    pub output_column_offset: u32,
    pub output_row_stride: NonZeroU32,
}

impl VocabularyLogitProjection {
    #[must_use]
    pub const fn full_rows(rows: LinearRows) -> Self {
        Self {
            output_column_offset: 0,
            output_row_stride: rows.output_column_count,
            rows,
        }
    }

    #[must_use]
    pub fn fixed_launch_shape(&self) -> FixedLaunchShape {
        self.rows.fixed_launch_shape(VOCABULARY_LOGIT_ROWS_KIND)
    }

    #[must_use]
    pub const fn planned_launch(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> PlannedKernelLaunch<DenseProjectionKernel> {
        self.rows
            .planned_launch(VOCABULARY_LOGIT_ROWS_KIND, fixed_shape)
    }

    /// # Errors
    ///
    /// Returns the [`DenseProjectionKernelsError`] of rows, a weight, slice bounds, or logits the projection's kernels cannot be launched with.
    pub fn validate(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> Result<(), DenseProjectionKernelsError> {
        let within_stride = self
            .output_column_offset
            .checked_add(self.rows.output_column_count.get())
            .is_some_and(|slice_end| slice_end <= self.output_row_stride.get());
        if !within_stride {
            return Err(
                DenseProjectionKernelsError::VocabularyLogitSliceOutOfStride {
                    output_column_offset: self.output_column_offset,
                    output_column_count: self.rows.output_column_count,
                    output_row_stride: self.output_row_stride,
                },
            );
        }

        self.rows
            .validate_projection(VOCABULARY_LOGIT_ROWS_KIND, fixed_shape)
            .and_then(|()| {
                BufferArgumentRequiredBytes {
                    argument: DenseProjectionBufferArgument::RouterLogitRowsOutputRows,
                    allocation: self.rows.output_rows,
                    required_byte_count: checked_region_byte_count(
                        &[self.rows.row_count.get(), self.output_row_stride.get()],
                        size_of::<f32>(),
                    ),
                }
                .ensure_satisfied()
                .map_err(DenseProjectionKernelsError::BufferArgumentRejected)
            })
    }
}
