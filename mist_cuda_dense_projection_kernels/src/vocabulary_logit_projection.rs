use mist_cuda_cubin_kernel_launcher::fixed_launch_shape::FixedLaunchShape;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;

use crate::constants::VOCABULARY_LOGIT_ROWS_KIND;
use crate::dense_projection_kernel::DenseProjectionKernel;
use crate::dense_projection_kernels_error::DenseProjectionKernelsError;
use crate::linear_rows::LinearRows;

#[derive(Clone, Copy, Debug)]
pub struct VocabularyLogitProjection {
    pub rows: LinearRows,
}

impl VocabularyLogitProjection {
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
    /// Returns the [`DenseProjectionKernelsError`] of rows, a weight or logits the projection's kernels cannot be launched with.
    pub fn validate(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> Result<(), DenseProjectionKernelsError> {
        self.rows
            .validate_projection(VOCABULARY_LOGIT_ROWS_KIND, fixed_shape)
    }
}
