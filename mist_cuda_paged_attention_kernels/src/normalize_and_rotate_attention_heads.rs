use std::num::NonZeroU32;

use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_cuda_cubin_kernel_launcher::constants::MAX_GRID_BLOCK_COUNT_Y;
use mist_cuda_cubin_kernel_launcher::constants::MAX_THREADS_PER_BLOCK;
use mist_cuda_cubin_kernel_launcher::fixed_launch_shape::FixedLaunchShape;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;

use crate::attention_head_normalization::AttentionHeadNormalization;
use crate::paged_attention_buffer_argument::PagedAttentionBufferArgument;
use crate::paged_attention_kernel::PagedAttentionKernel;
use crate::paged_attention_kernels_error::PagedAttentionKernelsError;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NormalizeAndRotateAttentionHeads<TCount = NonZeroU32> {
    pub query_heads: AttentionHeadNormalization,
    pub key_heads: AttentionHeadNormalization,
    pub rotary_cosines: CudaDeviceRegion,
    pub rotary_sines: CudaDeviceRegion,
    pub token_count: TCount,
    pub head_column_count: NonZeroU32,
    pub rotated_pair_count: NonZeroU32,
}

impl<TCount: CountExpression> NormalizeAndRotateAttentionHeads<TCount> {
    #[must_use]
    pub fn resolve(self, counts: &TCount::RoundCounts) -> NormalizeAndRotateAttentionHeads {
        let Self {
            query_heads,
            key_heads,
            rotary_cosines,
            rotary_sines,
            token_count,
            head_column_count,
            rotated_pair_count,
        } = self;

        NormalizeAndRotateAttentionHeads {
            query_heads,
            key_heads,
            rotary_cosines,
            rotary_sines,
            token_count: token_count.resolve(counts),
            head_column_count,
            rotated_pair_count,
        }
    }
}

impl NormalizeAndRotateAttentionHeads {
    pub(crate) const fn fixed_launch_shape(&self) -> FixedLaunchShape {
        FixedLaunchShape {
            block_count_y: self
                .query_heads
                .head_count
                .saturating_add(self.key_heads.head_count.get())
                .get(),
            ..FixedLaunchShape::block_per_row_in_whole_warps(self.head_column_count)
        }
    }

    pub(crate) const fn planned_launch(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> PlannedKernelLaunch<PagedAttentionKernel> {
        fixed_shape.planned_launch(
            PagedAttentionKernel::NormalizeAndRotateAttentionHeads,
            self.token_count.get(),
        )
    }

    pub(crate) fn validate(&self) -> Result<(), PagedAttentionKernelsError> {
        self.ensure_shape().and_then(|()| self.ensure_buffers())
    }

    fn ensure_buffers(&self) -> Result<(), PagedAttentionKernelsError> {
        let &Self {
            query_heads,
            key_heads,
            rotary_cosines,
            rotary_sines,
            token_count,
            head_column_count,
            rotated_pair_count,
        } = self;
        let head_rows_byte_count = |head_count: NonZeroU32| {
            checked_region_byte_count(
                &[token_count.get(), head_count.get(), head_column_count.get()],
                size_of::<u16>(),
            )
        };
        let scale_byte_count =
            checked_region_byte_count(&[head_column_count.get()], size_of::<f32>());
        let rotary_table_byte_count = checked_region_byte_count(
            &[token_count.get(), rotated_pair_count.get()],
            size_of::<f64>(),
        );

        [
            BufferArgumentRequiredBytes {
                argument:
                    PagedAttentionBufferArgument::NormalizeAndRotateAttentionHeadsQueryInputRows,
                allocation: query_heads.input_rows,
                required_byte_count: head_rows_byte_count(query_heads.head_count),
            },
            BufferArgumentRequiredBytes {
                argument:
                    PagedAttentionBufferArgument::NormalizeAndRotateAttentionHeadsQueryOutputRows,
                allocation: query_heads.output_rows,
                required_byte_count: head_rows_byte_count(query_heads.head_count),
            },
            BufferArgumentRequiredBytes {
                argument:
                    PagedAttentionBufferArgument::NormalizeAndRotateAttentionHeadsQueryNormScale,
                allocation: query_heads.scale,
                required_byte_count: scale_byte_count,
            },
            BufferArgumentRequiredBytes {
                argument:
                    PagedAttentionBufferArgument::NormalizeAndRotateAttentionHeadsKeyInputRows,
                allocation: key_heads.input_rows,
                required_byte_count: head_rows_byte_count(key_heads.head_count),
            },
            BufferArgumentRequiredBytes {
                argument:
                    PagedAttentionBufferArgument::NormalizeAndRotateAttentionHeadsKeyOutputRows,
                allocation: key_heads.output_rows,
                required_byte_count: head_rows_byte_count(key_heads.head_count),
            },
            BufferArgumentRequiredBytes {
                argument:
                    PagedAttentionBufferArgument::NormalizeAndRotateAttentionHeadsKeyNormScale,
                allocation: key_heads.scale,
                required_byte_count: scale_byte_count,
            },
            BufferArgumentRequiredBytes {
                argument:
                    PagedAttentionBufferArgument::NormalizeAndRotateAttentionHeadsRotaryCosines,
                allocation: rotary_cosines,
                required_byte_count: rotary_table_byte_count,
            },
            BufferArgumentRequiredBytes {
                argument: PagedAttentionBufferArgument::NormalizeAndRotateAttentionHeadsRotarySines,
                allocation: rotary_sines,
                required_byte_count: rotary_table_byte_count,
            },
        ]
        .into_iter()
        .try_for_each(BufferArgumentRequiredBytes::ensure_satisfied)
        .map_err(PagedAttentionKernelsError::BufferArgumentRejected)
    }

    fn ensure_shape(&self) -> Result<(), PagedAttentionKernelsError> {
        let [
            query_head_count,
            key_value_head_count,
            head_column_count,
            rotated_pair_count,
        ] = [
            self.query_heads.head_count,
            self.key_heads.head_count,
            self.head_column_count,
            self.rotated_pair_count,
        ]
        .map(NonZeroU32::get);

        (head_column_count <= MAX_THREADS_PER_BLOCK)
            .then_some(())
            .ok_or(
                PagedAttentionKernelsError::NormalizeAndRotateAttentionHeadsHeadColumnsPastBlockLimit {
                    head_column_count,
                    max_threads_per_block: MAX_THREADS_PER_BLOCK,
                },
            )
            .and_then(|()| {
                rotated_pair_count
                    .checked_mul(2)
                    .filter(|&rotated_column_count| rotated_column_count <= head_column_count)
                    .map(|_| ())
                    .ok_or(
                        PagedAttentionKernelsError::NormalizeAndRotateAttentionHeadsRotatedColumnsPastHead {
                            rotated_pair_count,
                            head_column_count,
                        },
                    )
            })
            .and_then(|()| {
                query_head_count
                    .checked_add(key_value_head_count)
                    .filter(|&head_count| head_count <= MAX_GRID_BLOCK_COUNT_Y)
                    .map(|_| ())
                    .ok_or(
                        PagedAttentionKernelsError::NormalizeAndRotateAttentionHeadsHeadsPastGridLimit {
                            query_head_count,
                            key_value_head_count,
                            max_grid_block_count_y: MAX_GRID_BLOCK_COUNT_Y,
                        },
                    )
            })
    }
}

impl<TCount> WithoutBuffers for NormalizeAndRotateAttentionHeads<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            query_heads: self.query_heads.without_buffers(),
            key_heads: self.key_heads.without_buffers(),
            rotary_cosines: self.rotary_cosines.without_buffers(),
            rotary_sines: self.rotary_sines.without_buffers(),
            ..self
        }
    }
}
