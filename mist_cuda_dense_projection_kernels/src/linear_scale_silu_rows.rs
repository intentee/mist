use mist_cuda_cubin_kernel_launcher::fixed_launch_shape::FixedLaunchShape;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;

use crate::constants::LINEAR_SCALE_SILU_ROWS_KIND;
use crate::dense_projection_kernel::DenseProjectionKernel;
use crate::dense_projection_kernels_error::DenseProjectionKernelsError;
use crate::linear_rows::LinearRows;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinearScaleSiluRows {
    pub rows: LinearRows,
    pub pre_silu_scale: f32,
}

impl LinearScaleSiluRows {
    pub(crate) fn fixed_launch_shape(&self) -> FixedLaunchShape {
        self.rows.fixed_launch_shape(LINEAR_SCALE_SILU_ROWS_KIND)
    }

    pub(crate) const fn planned_launch(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> PlannedKernelLaunch<DenseProjectionKernel> {
        self.rows
            .planned_launch(LINEAR_SCALE_SILU_ROWS_KIND, fixed_shape)
    }

    pub(crate) fn validate(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> Result<(), DenseProjectionKernelsError> {
        self.rows
            .validate_projection(LINEAR_SCALE_SILU_ROWS_KIND, fixed_shape)
    }
}
