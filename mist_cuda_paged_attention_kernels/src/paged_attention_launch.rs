use std::num::NonZeroU32;

use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_cuda_cubin_kernel_launcher::fixed_launch_shape::FixedLaunchShape;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;

use crate::attend_heads::AttendHeads;
use crate::derive_rotary_cosines_and_sines::DeriveRotaryCosinesAndSines;
use crate::kv_cells::KvCells;
use crate::normalize_and_rotate_attention_heads::NormalizeAndRotateAttentionHeads;
use crate::paged_attention_kernel::PagedAttentionKernel;
use crate::paged_attention_kernels_error::PagedAttentionKernelsError;
use crate::sigmoid_gate_elements::SigmoidGateElements;
use crate::write_kv_cells::WriteKvCells;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PagedAttentionLaunch<TCount = NonZeroU32> {
    AttendHeads(AttendHeads<TCount>),
    DeriveRotaryCosinesAndSines(DeriveRotaryCosinesAndSines<TCount>),
    NormalizeAndRotateAttentionHeads(NormalizeAndRotateAttentionHeads<TCount>),
    SigmoidGateElements(SigmoidGateElements<TCount>),
    WriteKvCells(WriteKvCells<TCount>),
}

impl<TCount: CountExpression> PagedAttentionLaunch<TCount> {
    #[must_use]
    pub fn resolve(self, counts: &TCount::RoundCounts) -> PagedAttentionLaunch {
        match self {
            Self::AttendHeads(arguments) => {
                PagedAttentionLaunch::AttendHeads(arguments.resolve(counts))
            }
            Self::DeriveRotaryCosinesAndSines(arguments) => {
                PagedAttentionLaunch::DeriveRotaryCosinesAndSines(arguments.resolve(counts))
            }
            Self::NormalizeAndRotateAttentionHeads(arguments) => {
                PagedAttentionLaunch::NormalizeAndRotateAttentionHeads(arguments.resolve(counts))
            }
            Self::SigmoidGateElements(arguments) => {
                PagedAttentionLaunch::SigmoidGateElements(arguments.resolve(counts))
            }
            Self::WriteKvCells(arguments) => {
                PagedAttentionLaunch::WriteKvCells(arguments.resolve(counts))
            }
        }
    }
}

impl PagedAttentionLaunch {
    #[must_use]
    pub fn fixed_launch_shape(&self) -> FixedLaunchShape {
        match self {
            Self::AttendHeads(arguments) => arguments.fixed_launch_shape(),
            Self::DeriveRotaryCosinesAndSines(DeriveRotaryCosinesAndSines {
                rotated_pair_count,
                ..
            }) => FixedLaunchShape::grid(NonZeroU32::MIN, *rotated_pair_count),
            Self::NormalizeAndRotateAttentionHeads(arguments) => arguments.fixed_launch_shape(),
            Self::SigmoidGateElements(_) => FixedLaunchShape::elementwise(),
            Self::WriteKvCells(WriteKvCells {
                kv_cells:
                    KvCells {
                        key_value_head_count,
                        head_dimension,
                        ..
                    },
                ..
            }) => FixedLaunchShape::grid(*key_value_head_count, *head_dimension),
        }
    }

    #[must_use]
    pub fn planned_launch(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> PlannedKernelLaunch<PagedAttentionKernel> {
        match self {
            Self::AttendHeads(arguments) => arguments.planned_launch(fixed_shape),
            Self::DeriveRotaryCosinesAndSines(arguments) => arguments.planned_launch(fixed_shape),
            Self::NormalizeAndRotateAttentionHeads(arguments) => {
                arguments.planned_launch(fixed_shape)
            }
            Self::SigmoidGateElements(SigmoidGateElements { element_count, .. }) => fixed_shape
                .planned_elementwise_launch(
                    PagedAttentionKernel::SigmoidGateElements,
                    *element_count,
                ),
            Self::WriteKvCells(WriteKvCells {
                token_count,
                kv_cells: KvCells { element, .. },
                ..
            }) => fixed_shape.planned_launch(element.write_kernel(), token_count.get()),
        }
    }

    /// # Errors
    ///
    /// Returns the [`PagedAttentionKernelsError`] of heads, keys or cells past what the kernels stage or the grid launches, of query heads not grouped by key-value heads, or of buffers too small for the launch.
    pub fn validate(&self) -> Result<(), PagedAttentionKernelsError> {
        match self {
            Self::AttendHeads(arguments) => arguments.validate(),
            Self::DeriveRotaryCosinesAndSines(arguments) => arguments.validate(),
            Self::NormalizeAndRotateAttentionHeads(arguments) => arguments.validate(),
            Self::SigmoidGateElements(arguments) => arguments.validate(),
            Self::WriteKvCells(arguments) => arguments.validate(),
        }
    }
}

impl<TCount> WithoutBuffers for PagedAttentionLaunch<TCount> {
    fn without_buffers(self) -> Self {
        match self {
            Self::AttendHeads(arguments) => Self::AttendHeads(arguments.without_buffers()),
            Self::DeriveRotaryCosinesAndSines(arguments) => {
                Self::DeriveRotaryCosinesAndSines(arguments.without_buffers())
            }
            Self::NormalizeAndRotateAttentionHeads(arguments) => {
                Self::NormalizeAndRotateAttentionHeads(arguments.without_buffers())
            }
            Self::SigmoidGateElements(arguments) => {
                Self::SigmoidGateElements(arguments.without_buffers())
            }
            Self::WriteKvCells(arguments) => Self::WriteKvCells(arguments.without_buffers()),
        }
    }
}
