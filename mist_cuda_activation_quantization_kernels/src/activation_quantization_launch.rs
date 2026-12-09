use std::num::NonZeroU32;

use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_cuda_cubin_kernel_launcher::fixed_launch_shape::FixedLaunchShape;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;

use crate::activation_quantization_kernel::ActivationQuantizationKernel;
use crate::activation_quantization_kernels_error::ActivationQuantizationKernelsError;
use crate::quantize_fp8_e4m3_token_rows::QuantizeFp8E4m3TokenRows;
use crate::quantize_nvfp4_token_rows::QuantizeNvfp4TokenRows;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ActivationQuantizationLaunch<TCount = NonZeroU32> {
    QuantizeFp8E4m3TokenRows(QuantizeFp8E4m3TokenRows<TCount>),
    QuantizeNvfp4TokenRows(QuantizeNvfp4TokenRows<TCount>),
}

impl<TCount: CountExpression> ActivationQuantizationLaunch<TCount> {
    #[must_use]
    pub fn resolve(self, counts: &TCount::RoundCounts) -> ActivationQuantizationLaunch {
        match self {
            Self::QuantizeFp8E4m3TokenRows(arguments) => {
                ActivationQuantizationLaunch::QuantizeFp8E4m3TokenRows(arguments.resolve(counts))
            }
            Self::QuantizeNvfp4TokenRows(arguments) => {
                ActivationQuantizationLaunch::QuantizeNvfp4TokenRows(arguments.resolve(counts))
            }
        }
    }
}

impl ActivationQuantizationLaunch {
    #[must_use]
    pub const fn fixed_launch_shape(&self) -> FixedLaunchShape {
        match self {
            Self::QuantizeFp8E4m3TokenRows(arguments) => arguments.fixed_launch_shape(),
            Self::QuantizeNvfp4TokenRows(_) => FixedLaunchShape::elementwise(),
        }
    }

    #[must_use]
    pub const fn planned_launch(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> PlannedKernelLaunch<ActivationQuantizationKernel> {
        match self {
            Self::QuantizeFp8E4m3TokenRows(QuantizeFp8E4m3TokenRows { token_count, .. }) => {
                fixed_shape.planned_launch(
                    ActivationQuantizationKernel::QuantizeFp8E4m3TokenRows,
                    token_count.get(),
                )
            }
            Self::QuantizeNvfp4TokenRows(arguments) => arguments.planned_launch(fixed_shape),
        }
    }

    /// # Errors
    ///
    /// Returns the [`ActivationQuantizationKernelsError`] of rows or buffers the kernel cannot quantize: columns that are not whole vectors or exceed a thread block, arguments not on vector boundaries, or buffers too small for the rows.
    pub fn validate(&self) -> Result<(), ActivationQuantizationKernelsError> {
        match self {
            Self::QuantizeFp8E4m3TokenRows(arguments) => arguments.validate(),
            Self::QuantizeNvfp4TokenRows(arguments) => arguments.validate(),
        }
    }
}

impl<TCount> WithoutBuffers for ActivationQuantizationLaunch<TCount> {
    fn without_buffers(self) -> Self {
        match self {
            Self::QuantizeFp8E4m3TokenRows(arguments) => {
                Self::QuantizeFp8E4m3TokenRows(arguments.without_buffers())
            }
            Self::QuantizeNvfp4TokenRows(arguments) => {
                Self::QuantizeNvfp4TokenRows(arguments.without_buffers())
            }
        }
    }
}
