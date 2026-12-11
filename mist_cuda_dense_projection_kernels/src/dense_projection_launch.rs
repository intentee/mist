use std::num::NonZeroU32;

use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_cuda_cubin_kernel_launcher::fixed_launch_shape::FixedLaunchShape;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;

use crate::constants::LINEAR_ROWS_KIND;
use crate::constants::ROUTER_LOGIT_ROWS_KIND;
use crate::dense_projection_kernel::DenseProjectionKernel;
use crate::dense_projection_kernels_error::DenseProjectionKernelsError;
use crate::fp8_e4m3_linear_rows::Fp8E4m3LinearRows;
use crate::fp8_e4m3_split_output_linear_rows::Fp8E4m3SplitOutputLinearRows;
use crate::linear_rows::LinearRows;
use crate::nvfp4_linear_rows::Nvfp4LinearRows;
use crate::paired_fp8_e4m3_and_bf16_projections::PairedFp8E4m3AndBf16Projections;
use crate::split_output_linear_rows::SplitOutputLinearRows;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DenseProjectionLaunch<TCount = NonZeroU32> {
    PairedFp8E4m3AndBf16Projections(PairedFp8E4m3AndBf16Projections<TCount>),
    Fp8E4m3LinearRows(Fp8E4m3LinearRows<TCount>),
    Fp8E4m3SplitOutputLinearRows(Fp8E4m3SplitOutputLinearRows<TCount>),
    LinearRows(LinearRows<TCount>),
    RouterLogitRows(LinearRows<TCount>),
    Nvfp4LinearRows(Nvfp4LinearRows<TCount>),
    SplitOutputLinearRows(SplitOutputLinearRows<TCount>),
}

impl<TCount: CountExpression> DenseProjectionLaunch<TCount> {
    #[must_use]
    pub fn resolve(self, counts: &TCount::RoundCounts) -> DenseProjectionLaunch {
        match self {
            Self::Fp8E4m3LinearRows(arguments) => {
                DenseProjectionLaunch::Fp8E4m3LinearRows(arguments.resolve(counts))
            }
            Self::Fp8E4m3SplitOutputLinearRows(arguments) => {
                DenseProjectionLaunch::Fp8E4m3SplitOutputLinearRows(arguments.resolve(counts))
            }
            Self::PairedFp8E4m3AndBf16Projections(arguments) => {
                DenseProjectionLaunch::PairedFp8E4m3AndBf16Projections(arguments.resolve(counts))
            }
            Self::LinearRows(arguments) => {
                DenseProjectionLaunch::LinearRows(arguments.resolve(counts))
            }
            Self::RouterLogitRows(arguments) => {
                DenseProjectionLaunch::RouterLogitRows(arguments.resolve(counts))
            }
            Self::Nvfp4LinearRows(arguments) => {
                DenseProjectionLaunch::Nvfp4LinearRows(arguments.resolve(counts))
            }
            Self::SplitOutputLinearRows(arguments) => {
                DenseProjectionLaunch::SplitOutputLinearRows(arguments.resolve(counts))
            }
        }
    }
}

impl DenseProjectionLaunch {
    #[must_use]
    pub fn fixed_launch_shape(&self) -> FixedLaunchShape {
        match self {
            Self::RouterLogitRows(projection) => {
                projection.fixed_launch_shape(ROUTER_LOGIT_ROWS_KIND)
            }
            Self::LinearRows(projection) => projection.fixed_launch_shape(LINEAR_ROWS_KIND),
            Self::Nvfp4LinearRows(arguments) => arguments.fixed_launch_shape(),
            Self::Fp8E4m3LinearRows(arguments) => arguments.fixed_launch_shape(),
            Self::Fp8E4m3SplitOutputLinearRows(arguments) => arguments.fixed_launch_shape(),
            Self::PairedFp8E4m3AndBf16Projections(arguments) => arguments.fixed_launch_shape(),
            Self::SplitOutputLinearRows(arguments) => arguments.fixed_launch_shape(),
        }
    }

    #[must_use]
    pub fn planned_launch(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> PlannedKernelLaunch<DenseProjectionKernel> {
        match self {
            Self::RouterLogitRows(projection) => {
                projection.planned_launch(ROUTER_LOGIT_ROWS_KIND, fixed_shape)
            }
            Self::Fp8E4m3LinearRows(arguments) => arguments.planned_launch(fixed_shape),
            Self::Fp8E4m3SplitOutputLinearRows(arguments) => arguments.planned_launch(fixed_shape),
            Self::PairedFp8E4m3AndBf16Projections(arguments) => {
                arguments.planned_launch(fixed_shape)
            }
            Self::LinearRows(projection) => {
                projection.planned_launch(LINEAR_ROWS_KIND, fixed_shape)
            }
            Self::Nvfp4LinearRows(arguments) => arguments.planned_launch(fixed_shape),
            Self::SplitOutputLinearRows(arguments) => arguments.planned_launch(fixed_shape),
        }
    }

    /// # Errors
    ///
    /// Returns the [`DenseProjectionKernelsError`] of arguments the kernel cannot be launched with.
    pub fn validate(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> Result<(), DenseProjectionKernelsError> {
        match self {
            Self::RouterLogitRows(arguments) => {
                arguments.validate_projection(ROUTER_LOGIT_ROWS_KIND, fixed_shape)
            }
            Self::Fp8E4m3LinearRows(arguments) => arguments.validate(fixed_shape),
            Self::Fp8E4m3SplitOutputLinearRows(arguments) => arguments.validate(fixed_shape),
            Self::PairedFp8E4m3AndBf16Projections(arguments) => arguments.validate(fixed_shape),
            Self::LinearRows(arguments) => arguments.validate_linear_rows(fixed_shape),
            Self::Nvfp4LinearRows(arguments) => arguments.validate(fixed_shape),
            Self::SplitOutputLinearRows(arguments) => arguments.validate(fixed_shape),
        }
    }
}

impl<TCount> WithoutBuffers for DenseProjectionLaunch<TCount> {
    fn without_buffers(self) -> Self {
        match self {
            Self::PairedFp8E4m3AndBf16Projections(paired_fp8_e4m3_and_bf16_projections) => {
                Self::PairedFp8E4m3AndBf16Projections(
                    paired_fp8_e4m3_and_bf16_projections.without_buffers(),
                )
            }
            Self::Fp8E4m3LinearRows(fp8_e4m3_linear_rows) => {
                Self::Fp8E4m3LinearRows(fp8_e4m3_linear_rows.without_buffers())
            }
            Self::Fp8E4m3SplitOutputLinearRows(fp8_e4m3_split_output_linear_rows) => {
                Self::Fp8E4m3SplitOutputLinearRows(
                    fp8_e4m3_split_output_linear_rows.without_buffers(),
                )
            }
            Self::LinearRows(linear_rows) => Self::LinearRows(linear_rows.without_buffers()),
            Self::RouterLogitRows(logit_rows) => {
                Self::RouterLogitRows(logit_rows.without_buffers())
            }
            Self::Nvfp4LinearRows(nvfp4_linear_rows) => {
                Self::Nvfp4LinearRows(nvfp4_linear_rows.without_buffers())
            }
            Self::SplitOutputLinearRows(split_output_linear_rows) => {
                Self::SplitOutputLinearRows(split_output_linear_rows.without_buffers())
            }
        }
    }
}
