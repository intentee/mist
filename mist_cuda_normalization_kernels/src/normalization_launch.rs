use std::num::NonZeroU32;

use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_cuda_cubin_kernel_launcher::fixed_launch_shape::FixedLaunchShape;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_kernel_buffer_argument_checks::constants::BF16_ELEMENTS_PER_VECTOR_ACCESS;

use crate::add_rms_norm_and_quantize_rows::AddRmsNormAndQuantizeRows;
use crate::add_rms_norm_rows::AddRmsNormRows;
use crate::constants::GATED_RMS_NORM_ROWS_PER_THREAD_BLOCK;
use crate::gated_rms_norm_rows::GatedRmsNormRows;
use crate::layer_norm_rows::LayerNormRows;
use crate::normalization_kernel::NormalizationKernel;
use crate::normalization_kernels_error::NormalizationKernelsError;
use crate::rms_norm_rows::RmsNormRows;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NormalizationLaunch<TCount = NonZeroU32> {
    AddRmsNormAndQuantize(AddRmsNormAndQuantizeRows<TCount>),
    AddRmsNorm(AddRmsNormRows<TCount>),
    F32LayerNorm(LayerNormRows<TCount>),
    GatedRmsNorm(GatedRmsNormRows<TCount>),
    LayerNorm(LayerNormRows<TCount>),
    RmsNorm(RmsNormRows<TCount>),
}

impl<TCount: CountExpression> NormalizationLaunch<TCount> {
    #[must_use]
    pub fn resolve(self, counts: &TCount::RoundCounts) -> NormalizationLaunch {
        match self {
            Self::AddRmsNormAndQuantize(arguments) => {
                NormalizationLaunch::AddRmsNormAndQuantize(arguments.resolve(counts))
            }
            Self::AddRmsNorm(arguments) => {
                NormalizationLaunch::AddRmsNorm(arguments.resolve(counts))
            }
            Self::F32LayerNorm(arguments) => {
                NormalizationLaunch::F32LayerNorm(arguments.resolve(counts))
            }
            Self::GatedRmsNorm(arguments) => {
                NormalizationLaunch::GatedRmsNorm(arguments.resolve(counts))
            }
            Self::LayerNorm(arguments) => NormalizationLaunch::LayerNorm(arguments.resolve(counts)),
            Self::RmsNorm(arguments) => NormalizationLaunch::RmsNorm(arguments.resolve(counts)),
        }
    }
}

impl NormalizationLaunch {
    #[must_use]
    pub const fn fixed_launch_shape(&self) -> FixedLaunchShape {
        match self {
            Self::AddRmsNormAndQuantize(AddRmsNormAndQuantizeRows {
                norm: AddRmsNormRows { column_count, .. },
                ..
            })
            | Self::AddRmsNorm(AddRmsNormRows { column_count, .. })
            | Self::RmsNorm(RmsNormRows { column_count, .. }) => {
                FixedLaunchShape::block_per_row_in_whole_warps(
                    column_count.div_ceil(BF16_ELEMENTS_PER_VECTOR_ACCESS),
                )
            }
            Self::F32LayerNorm(LayerNormRows { column_count, .. })
            | Self::LayerNorm(LayerNormRows { column_count, .. }) => {
                FixedLaunchShape::block_per_row_in_whole_warps(*column_count)
            }
            Self::GatedRmsNorm(_) => {
                FixedLaunchShape::warp_per_row(GATED_RMS_NORM_ROWS_PER_THREAD_BLOCK)
            }
        }
    }

    #[must_use]
    pub const fn planned_launch(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> PlannedKernelLaunch<NormalizationKernel> {
        match self {
            Self::AddRmsNormAndQuantize(arguments) => {
                fixed_shape.planned_launch(arguments.kernel(), arguments.norm.token_count.get())
            }
            Self::AddRmsNorm(AddRmsNormRows { token_count, .. }) => {
                fixed_shape.planned_launch(NormalizationKernel::AddRmsNorm, token_count.get())
            }
            Self::F32LayerNorm(LayerNormRows { row_count, .. }) => {
                fixed_shape.planned_launch(NormalizationKernel::F32LayerNorm, row_count.get())
            }
            Self::GatedRmsNorm(GatedRmsNormRows {
                token_count,
                heads_per_token,
                ..
            }) => fixed_shape.planned_launch(
                NormalizationKernel::GatedRmsNorm,
                token_count
                    .get()
                    .saturating_mul(heads_per_token.get())
                    .div_ceil(GATED_RMS_NORM_ROWS_PER_THREAD_BLOCK.get()),
            ),
            Self::LayerNorm(LayerNormRows { row_count, .. }) => {
                fixed_shape.planned_launch(NormalizationKernel::LayerNorm, row_count.get())
            }
            Self::RmsNorm(RmsNormRows { token_count, .. }) => {
                fixed_shape.planned_launch(NormalizationKernel::RmsNorm, token_count.get())
            }
        }
    }

    /// # Errors
    ///
    /// Returns the [`NormalizationKernelsError`] of rows the kernel cannot normalize: columns past a block or not whole vectors, arguments not on vector boundaries, quantized rows of other columns, or buffers too small for the rows.
    pub fn validate(&self) -> Result<(), NormalizationKernelsError> {
        match self {
            Self::AddRmsNormAndQuantize(arguments) => arguments.validate(),
            Self::AddRmsNorm(arguments) => {
                arguments.validate_for_kernel(NormalizationKernel::AddRmsNorm)
            }
            Self::F32LayerNorm(arguments) => arguments.validate_f32_layer_norm_rows(),
            Self::GatedRmsNorm(arguments) => arguments.validate(),
            Self::LayerNorm(arguments) => arguments.validate_layer_norm_rows(),
            Self::RmsNorm(arguments) => arguments.validate(),
        }
    }
}

impl<TCount> WithoutBuffers for NormalizationLaunch<TCount> {
    fn without_buffers(self) -> Self {
        match self {
            Self::AddRmsNormAndQuantize(arguments) => {
                Self::AddRmsNormAndQuantize(arguments.without_buffers())
            }
            Self::AddRmsNorm(arguments) => Self::AddRmsNorm(arguments.without_buffers()),
            Self::F32LayerNorm(arguments) => Self::F32LayerNorm(arguments.without_buffers()),
            Self::GatedRmsNorm(arguments) => Self::GatedRmsNorm(arguments.without_buffers()),
            Self::LayerNorm(arguments) => Self::LayerNorm(arguments.without_buffers()),
            Self::RmsNorm(arguments) => Self::RmsNorm(arguments.without_buffers()),
        }
    }
}
