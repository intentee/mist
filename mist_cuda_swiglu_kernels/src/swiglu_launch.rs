use mist_cuda_cubin_kernel_launcher::fixed_launch_shape::FixedLaunchShape;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;

use crate::swiglu_and_quantize_nvfp4_rows::SwigluAndQuantizeNvfp4Rows;
use crate::swiglu_kernel::SwigluKernel;
use crate::swiglu_kernels_error::SwigluKernelsError;
use crate::swiglu_rows::SwigluRows;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SwigluLaunch {
    SwigluAndQuantizeNvfp4Rows(SwigluAndQuantizeNvfp4Rows),
    SwigluRows(SwigluRows),
}

impl SwigluLaunch {
    #[must_use]
    pub const fn fixed_launch_shape(&self) -> FixedLaunchShape {
        match self {
            Self::SwigluAndQuantizeNvfp4Rows(_) => {
                FixedLaunchShape::elementwise_blocks_of_one_warp_per_scheduler()
            }
            Self::SwigluRows(arguments) => arguments.fixed_launch_shape(),
        }
    }

    #[must_use]
    pub const fn planned_launch(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> PlannedKernelLaunch<SwigluKernel> {
        match self {
            Self::SwigluAndQuantizeNvfp4Rows(arguments) => arguments.planned_launch(fixed_shape),
            Self::SwigluRows(SwigluRows { token_count, .. }) => {
                fixed_shape.planned_launch(SwigluKernel::SwigluRows, token_count.get())
            }
        }
    }

    /// # Errors
    ///
    /// Returns the [`SwigluKernelsError`] of rows the kernel cannot read or write: columns that are not whole vectors or need more blocks than the grid allows, arguments not on vector boundaries, or buffers too small for the rows.
    pub fn validate(&self, fixed_shape: FixedLaunchShape) -> Result<(), SwigluKernelsError> {
        match self {
            Self::SwigluAndQuantizeNvfp4Rows(arguments) => arguments.validate(),
            Self::SwigluRows(arguments) => arguments.validate(fixed_shape),
        }
    }
}
