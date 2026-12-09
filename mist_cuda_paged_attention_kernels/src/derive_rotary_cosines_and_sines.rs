use std::num::NonZeroU32;

use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_cuda_cubin_kernel_launcher::constants::MAX_THREADS_PER_BLOCK;
use mist_cuda_cubin_kernel_launcher::fixed_launch_shape::FixedLaunchShape;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;

use crate::paged_attention_buffer_argument::PagedAttentionBufferArgument;
use crate::paged_attention_kernel::PagedAttentionKernel;
use crate::paged_attention_kernels_error::PagedAttentionKernelsError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeriveRotaryCosinesAndSines<TCount = NonZeroU32> {
    pub positions: CudaDeviceRegion,
    pub inverse_frequencies: CudaDeviceRegion,
    pub token_count: TCount,
    pub rotated_pair_count: NonZeroU32,
    pub rotary_cosines: CudaDeviceRegion,
    pub rotary_sines: CudaDeviceRegion,
}

impl<TCount: CountExpression> DeriveRotaryCosinesAndSines<TCount> {
    #[must_use]
    pub fn resolve(self, counts: &TCount::RoundCounts) -> DeriveRotaryCosinesAndSines {
        let Self {
            positions,
            inverse_frequencies,
            token_count,
            rotated_pair_count,
            rotary_cosines,
            rotary_sines,
        } = self;

        DeriveRotaryCosinesAndSines {
            positions,
            inverse_frequencies,
            token_count: token_count.resolve(counts),
            rotated_pair_count,
            rotary_cosines,
            rotary_sines,
        }
    }
}

impl DeriveRotaryCosinesAndSines {
    pub(crate) const fn planned_launch(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> PlannedKernelLaunch<PagedAttentionKernel> {
        fixed_shape.planned_launch(
            PagedAttentionKernel::DeriveRotaryCosinesAndSines,
            self.token_count.get(),
        )
    }

    pub(crate) fn validate(&self) -> Result<(), PagedAttentionKernelsError> {
        let &Self {
            positions,
            inverse_frequencies,
            token_count,
            rotated_pair_count,
            rotary_cosines,
            rotary_sines,
        } = self;
        let [token_count, rotated_pair_count] =
            [token_count, rotated_pair_count].map(NonZeroU32::get);
        let table_byte_count =
            checked_region_byte_count(&[token_count, rotated_pair_count], size_of::<f64>());

        (rotated_pair_count <= MAX_THREADS_PER_BLOCK)
            .then_some(())
            .ok_or(
                PagedAttentionKernelsError::DeriveRotaryCosinesAndSinesRotatedPairsPastBlockLimit {
                    rotated_pair_count,
                    max_threads_per_block: MAX_THREADS_PER_BLOCK,
                },
            )
            .and_then(|()| {
                [
                    BufferArgumentRequiredBytes {
                        argument: PagedAttentionBufferArgument::DeriveRotaryCosinesAndSinesPositions,
                        allocation: positions,
                        required_byte_count: checked_region_byte_count(
                            &[token_count],
                            size_of::<u32>(),
                        ),
                    },
                    BufferArgumentRequiredBytes {
                        argument:
                            PagedAttentionBufferArgument::DeriveRotaryCosinesAndSinesInverseFrequencies,
                        allocation: inverse_frequencies,
                        required_byte_count: checked_region_byte_count(
                            &[rotated_pair_count],
                            size_of::<f64>(),
                        ),
                    },
                    BufferArgumentRequiredBytes {
                        argument: PagedAttentionBufferArgument::DeriveRotaryCosinesAndSinesRotaryCosines,
                        allocation: rotary_cosines,
                        required_byte_count: table_byte_count,
                    },
                    BufferArgumentRequiredBytes {
                        argument: PagedAttentionBufferArgument::DeriveRotaryCosinesAndSinesRotarySines,
                        allocation: rotary_sines,
                        required_byte_count: table_byte_count,
                    },
                ]
                .into_iter()
                .try_for_each(BufferArgumentRequiredBytes::ensure_satisfied)
                .map_err(PagedAttentionKernelsError::BufferArgumentRejected)
            })
    }
}

impl<TCount> WithoutBuffers for DeriveRotaryCosinesAndSines<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            positions: self.positions.without_buffers(),
            inverse_frequencies: self.inverse_frequencies.without_buffers(),
            rotary_cosines: self.rotary_cosines.without_buffers(),
            rotary_sines: self.rotary_sines.without_buffers(),
            ..self
        }
    }
}
