use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::attention_head_normalization::AttentionHeadNormalization;
use crate::buffer_requirement::BufferRequirement;
use crate::constants::ATTENTION_TILING;
use crate::constants::MAX_GRID_BLOCK_COUNT_Y;
use crate::constants::MAX_THREADS_PER_BLOCK;
use crate::count_expression::CountExpression;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::fixed_launch_shape::FixedLaunchShape;
use crate::kernel_buffer_argument::KernelBufferArgument;

#[derive(Clone, Copy, Debug)]
pub struct NormalizeAndRotateAttentionHeads<TCount = NonZeroU32> {
    pub query_heads: AttentionHeadNormalization,
    pub key_heads: AttentionHeadNormalization,
    pub positions: CudaDeviceRegion,
    pub inverse_frequencies: CudaDeviceRegion,
    pub token_count: TCount,
    pub head_column_count: NonZeroU32,
    pub rotated_pair_count: NonZeroU32,
}

impl<TCount: CountExpression> NormalizeAndRotateAttentionHeads<TCount> {
    #[must_use]
    pub fn resolve(self, counts: TCount::Counts) -> NormalizeAndRotateAttentionHeads {
        let Self {
            query_heads,
            key_heads,
            positions,
            inverse_frequencies,
            token_count,
            head_column_count,
            rotated_pair_count,
        } = self;

        NormalizeAndRotateAttentionHeads {
            query_heads,
            key_heads,
            positions,
            inverse_frequencies,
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
            ..FixedLaunchShape::whole_warp_row(self.head_column_count)
        }
    }

    pub(crate) fn validate(&self) -> Result<(), CudaKernelsError> {
        self.ensure_shape().and_then(|()| self.ensure_buffers())
    }

    fn ensure_buffers(&self) -> Result<(), CudaKernelsError> {
        let &Self {
            query_heads,
            key_heads,
            positions,
            inverse_frequencies,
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

        [
            BufferRequirement {
                argument: KernelBufferArgument::NormalizeAndRotateAttentionHeadsQueryInputRows,
                allocation: query_heads.input_rows,
                required_byte_count: head_rows_byte_count(query_heads.head_count),
            },
            BufferRequirement {
                argument: KernelBufferArgument::NormalizeAndRotateAttentionHeadsQueryOutputRows,
                allocation: query_heads.output_rows,
                required_byte_count: head_rows_byte_count(query_heads.head_count),
            },
            BufferRequirement {
                argument: KernelBufferArgument::NormalizeAndRotateAttentionHeadsQueryNormScale,
                allocation: query_heads.scale,
                required_byte_count: scale_byte_count,
            },
            BufferRequirement {
                argument: KernelBufferArgument::NormalizeAndRotateAttentionHeadsKeyInputRows,
                allocation: key_heads.input_rows,
                required_byte_count: head_rows_byte_count(key_heads.head_count),
            },
            BufferRequirement {
                argument: KernelBufferArgument::NormalizeAndRotateAttentionHeadsKeyOutputRows,
                allocation: key_heads.output_rows,
                required_byte_count: head_rows_byte_count(key_heads.head_count),
            },
            BufferRequirement {
                argument: KernelBufferArgument::NormalizeAndRotateAttentionHeadsKeyNormScale,
                allocation: key_heads.scale,
                required_byte_count: scale_byte_count,
            },
            BufferRequirement {
                argument: KernelBufferArgument::NormalizeAndRotateAttentionHeadsPositions,
                allocation: positions,
                required_byte_count: checked_region_byte_count(
                    &[token_count.get()],
                    size_of::<u32>(),
                ),
            },
            BufferRequirement {
                argument: KernelBufferArgument::NormalizeAndRotateAttentionHeadsInverseFrequencies,
                allocation: inverse_frequencies,
                required_byte_count: checked_region_byte_count(
                    &[rotated_pair_count.get()],
                    size_of::<f64>(),
                ),
            },
        ]
        .into_iter()
        .try_for_each(BufferRequirement::ensure_satisfied)
    }

    fn ensure_shape(&self) -> Result<(), CudaKernelsError> {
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
        let max_rotated_pair_count = ATTENTION_TILING.max_head_dimension / 2;

        (head_column_count <= MAX_THREADS_PER_BLOCK)
            .then_some(())
            .ok_or(
                CudaKernelsError::NormalizeAndRotateAttentionHeadsHeadColumnsPastBlockLimit {
                    head_column_count,
                    max_threads_per_block: MAX_THREADS_PER_BLOCK,
                },
            )
            .and_then(|()| {
                (rotated_pair_count <= max_rotated_pair_count)
                    .then_some(())
                    .ok_or(
                        CudaKernelsError::NormalizeAndRotateAttentionHeadsRotatedPairsPastStagedMax {
                            rotated_pair_count,
                            max_rotated_pair_count,
                        },
                    )
            })
            .and_then(|()| {
                rotated_pair_count
                    .checked_mul(2)
                    .filter(|&rotated_column_count| rotated_column_count <= head_column_count)
                    .map(|_| ())
                    .ok_or(
                        CudaKernelsError::NormalizeAndRotateAttentionHeadsRotatedColumnsPastHead {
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
                        CudaKernelsError::NormalizeAndRotateAttentionHeadsHeadsPastGridLimit {
                            query_head_count,
                            key_value_head_count,
                            max_grid_block_count_y: MAX_GRID_BLOCK_COUNT_Y,
                        },
                    )
            })
    }
}
