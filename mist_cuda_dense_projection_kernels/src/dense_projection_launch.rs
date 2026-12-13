use mist_cuda_cubin_kernel_launcher::fixed_launch_shape::FixedLaunchShape;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;

use crate::constants::LINEAR_ROWS_KIND;
use crate::constants::ROUTER_LOGIT_ROWS_KIND;
use crate::dense_projection_kernel::DenseProjectionKernel;
use crate::dense_projection_kernels_error::DenseProjectionKernelsError;
use crate::fp8_e4m3_linear_rows::Fp8E4m3LinearRows;
use crate::fp8_e4m3_split_output_linear_rows::Fp8E4m3SplitOutputLinearRows;
use crate::linear_rows::LinearRows;
use crate::linear_scale_silu_rows::LinearScaleSiluRows;
use crate::linear_stream_mix_rows::LinearStreamMixRows;
use crate::nvfp4_linear_rows::Nvfp4LinearRows;
use crate::paired_fp8_e4m3_and_bf16_projections::PairedFp8E4m3AndBf16Projections;
use crate::router_and_split_output_linear_rows::RouterAndSplitOutputLinearRows;
use crate::split_output_linear_rows::SplitOutputLinearRows;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DenseProjectionLaunch {
    PairedFp8E4m3AndBf16Projections(PairedFp8E4m3AndBf16Projections),
    Fp8E4m3LinearRows(Fp8E4m3LinearRows),
    Fp8E4m3SplitOutputLinearRows(Fp8E4m3SplitOutputLinearRows),
    LinearRows(LinearRows),
    LinearScaleSiluRows(LinearScaleSiluRows),
    LinearStreamMixRows(LinearStreamMixRows),
    RouterAndSplitOutputLinearRows(RouterAndSplitOutputLinearRows),
    RouterLogitRows(LinearRows),
    Nvfp4LinearRows(Nvfp4LinearRows),
    Nvfp4LogitRows(Nvfp4LinearRows),
    SplitOutputLinearRows(SplitOutputLinearRows),
}

impl DenseProjectionLaunch {
    #[must_use]
    pub fn fixed_launch_shape(&self) -> FixedLaunchShape {
        match self {
            Self::RouterLogitRows(projection) => {
                projection.fixed_launch_shape(ROUTER_LOGIT_ROWS_KIND)
            }
            Self::LinearRows(projection) => projection.fixed_launch_shape(LINEAR_ROWS_KIND),
            Self::LinearScaleSiluRows(arguments) => arguments.fixed_launch_shape(),
            Self::LinearStreamMixRows(arguments) => arguments.fixed_launch_shape(),
            Self::RouterAndSplitOutputLinearRows(arguments) => arguments.fixed_launch_shape(),
            Self::Nvfp4LinearRows(arguments) | Self::Nvfp4LogitRows(arguments) => {
                arguments.fixed_launch_shape()
            }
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
            Self::LinearScaleSiluRows(arguments) => arguments.planned_launch(fixed_shape),
            Self::LinearStreamMixRows(arguments) => arguments.planned_launch(fixed_shape),
            Self::RouterAndSplitOutputLinearRows(arguments) => {
                arguments.planned_launch(fixed_shape)
            }
            Self::Nvfp4LinearRows(arguments) => arguments.planned_launch(fixed_shape),
            Self::Nvfp4LogitRows(arguments) => arguments.planned_logit_launch(fixed_shape),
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
            Self::LinearScaleSiluRows(arguments) => arguments.validate(fixed_shape),
            Self::LinearStreamMixRows(arguments) => arguments.validate(fixed_shape),
            Self::RouterAndSplitOutputLinearRows(arguments) => arguments.validate(fixed_shape),
            Self::Nvfp4LinearRows(arguments) => arguments.validate(fixed_shape),
            Self::Nvfp4LogitRows(arguments) => arguments.validate_logits(fixed_shape),
            Self::SplitOutputLinearRows(arguments) => arguments.validate(fixed_shape),
        }
    }
}
