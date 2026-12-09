use std::num::NonZeroU32;

use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_cuda_cubin_kernel_launcher::fixed_launch_shape::FixedLaunchShape;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;

use crate::embedding_lookup_kernel::EmbeddingLookupKernel;
use crate::embedding_lookup_kernels_error::EmbeddingLookupKernelsError;
use crate::gather_embedding_rows::GatherEmbeddingRows;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EmbeddingLookupLaunch<TCount = NonZeroU32> {
    GatherEmbeddingRows(GatherEmbeddingRows<TCount>),
    GatherF32EmbeddingRows(GatherEmbeddingRows<TCount>),
}

impl<TCount: CountExpression> EmbeddingLookupLaunch<TCount> {
    #[must_use]
    pub fn resolve(self, counts: &TCount::RoundCounts) -> EmbeddingLookupLaunch {
        match self {
            Self::GatherEmbeddingRows(arguments) => {
                EmbeddingLookupLaunch::GatherEmbeddingRows(arguments.resolve(counts))
            }
            Self::GatherF32EmbeddingRows(arguments) => {
                EmbeddingLookupLaunch::GatherF32EmbeddingRows(arguments.resolve(counts))
            }
        }
    }
}

impl EmbeddingLookupLaunch {
    #[must_use]
    pub const fn fixed_launch_shape(&self) -> FixedLaunchShape {
        match self {
            Self::GatherEmbeddingRows(GatherEmbeddingRows { column_count, .. })
            | Self::GatherF32EmbeddingRows(GatherEmbeddingRows { column_count, .. }) => {
                FixedLaunchShape::block_per_row(*column_count)
            }
        }
    }

    #[must_use]
    pub const fn planned_launch(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> PlannedKernelLaunch<EmbeddingLookupKernel> {
        match self {
            Self::GatherEmbeddingRows(GatherEmbeddingRows { token_count, .. }) => fixed_shape
                .planned_launch(
                    EmbeddingLookupKernel::GatherEmbeddingRows,
                    token_count.get(),
                ),
            Self::GatherF32EmbeddingRows(GatherEmbeddingRows { token_count, .. }) => fixed_shape
                .planned_launch(
                    EmbeddingLookupKernel::GatherF32EmbeddingRows,
                    token_count.get(),
                ),
        }
    }

    /// # Errors
    ///
    /// Returns the [`EmbeddingLookupKernelsError`] of a buffer too small for its rows or token ids, or of a buffer whose required byte count overflows.
    pub fn validate(&self) -> Result<(), EmbeddingLookupKernelsError> {
        match self {
            Self::GatherEmbeddingRows(arguments) => arguments.validate_gather_embedding_rows(),
            Self::GatherF32EmbeddingRows(arguments) => {
                arguments.validate_gather_f32_embedding_rows()
            }
        }
    }

    pub(crate) const fn arguments(&self) -> GatherEmbeddingRows {
        match self {
            Self::GatherEmbeddingRows(arguments) | Self::GatherF32EmbeddingRows(arguments) => {
                *arguments
            }
        }
    }
}

impl<TCount> WithoutBuffers for EmbeddingLookupLaunch<TCount> {
    fn without_buffers(self) -> Self {
        match self {
            Self::GatherEmbeddingRows(arguments) => {
                Self::GatherEmbeddingRows(arguments.without_buffers())
            }
            Self::GatherF32EmbeddingRows(arguments) => {
                Self::GatherF32EmbeddingRows(arguments.without_buffers())
            }
        }
    }
}
