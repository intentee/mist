use std::num::NonZeroU32;

use mist_attention_query_tile::attention_query_tile::AttentionQueryTile;
use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::buffer_requirement::BufferRequirement;
use crate::constants::ATTENTION_KEY_SLICE_COUNT;
use crate::constants::MAX_GRID_BLOCK_COUNT_Y;
use crate::constants::MAX_THREADS_PER_BLOCK;
use crate::constants::THREADS_PER_WARP;
use crate::count_expression::CountExpression;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::fixed_launch_shape::FixedLaunchShape;
use crate::kernel_buffer_argument::KernelBufferArgument;
use crate::kv_cells::KvCells;
use crate::launch_shape::LaunchShape;
use crate::planned_kernel_launch::PlannedKernelLaunch;
use crate::token_key_ranges::TokenKeyRanges;

#[derive(Clone, Copy, Debug)]
pub struct AttendHeads<TCount = NonZeroU32> {
    pub queries: CudaDeviceRegion,
    pub query_head_count: NonZeroU32,
    pub token_count: TCount,
    pub query_tiles: CudaDeviceRegion,
    pub query_tile_count: TCount,
    pub kv_cells: KvCells,
    pub token_key_ranges: TokenKeyRanges<TCount>,
    pub scale: f64,
    pub output: CudaDeviceRegion,
}

impl<TCount: CountExpression> AttendHeads<TCount> {
    #[must_use]
    pub fn resolve(self, counts: TCount::Counts) -> AttendHeads {
        let Self {
            queries,
            query_head_count,
            token_count,
            query_tiles,
            query_tile_count,
            kv_cells,
            token_key_ranges,
            scale,
            output,
        } = self;

        AttendHeads {
            queries,
            query_head_count,
            token_count: token_count.resolve(counts),
            query_tiles,
            query_tile_count: query_tile_count.resolve(counts),
            kv_cells,
            token_key_ranges: token_key_ranges.resolve(counts),
            scale,
            output,
        }
    }
}

impl AttendHeads {
    pub fn query_tiles_of_segment(
        first_token: u32,
        token_count: u32,
    ) -> impl Iterator<Item = AttentionQueryTile> {
        (0..token_count.div_ceil(ATTENTION_KEY_SLICE_COUNT)).map(move |tile_index| {
            let token_offset = tile_index.saturating_mul(ATTENTION_KEY_SLICE_COUNT);

            AttentionQueryTile {
                first_token: first_token.saturating_add(token_offset),
                token_count: token_count
                    .saturating_sub(token_offset)
                    .min(ATTENTION_KEY_SLICE_COUNT),
            }
        })
    }

    pub(crate) fn planned_launch(
        &self,
        fixed_shape: FixedLaunchShape,
        resident_thread_capacity: NonZeroU32,
    ) -> PlannedKernelLaunch {
        let &Self {
            query_head_count,
            token_count,
            query_tile_count,
            kv_cells:
                KvCells {
                    key_value_head_count,
                    element,
                    ..
                },
            ..
        } = self;

        let per_query_head_launch_threads = u64::from(query_tile_count.get())
            .saturating_mul(u64::from(fixed_shape.block_count_y))
            .saturating_mul(u64::from(fixed_shape.threads_per_block));

        if query_tile_count.get() == token_count.get()
            && per_query_head_launch_threads > u64::from(resident_thread_capacity.get())
        {
            let passes_per_query_head_group =
                (query_head_count.get() / key_value_head_count).div_ceil(ATTENTION_KEY_SLICE_COUNT);

            PlannedKernelLaunch {
                kernel: element.query_head_group_attention_kernel(),
                shape: LaunchShape {
                    block_count_x: query_tile_count.get(),
                    block_count_y: key_value_head_count
                        .get()
                        .saturating_mul(passes_per_query_head_group),
                    threads_per_block: fixed_shape.threads_per_block,
                },
            }
        } else {
            fixed_shape.planned_launch(
                element.query_head_attention_kernel(),
                query_tile_count.get(),
            )
        }
    }

    pub(crate) fn validate(&self) -> Result<(), CudaKernelsError> {
        self.ensure_shape().and_then(|()| self.ensure_buffers())
    }

    fn ensure_buffers(&self) -> Result<(), CudaKernelsError> {
        let &Self {
            queries,
            query_head_count,
            token_count,
            query_tiles,
            query_tile_count,
            kv_cells:
                kv_cells @ KvCells {
                    key_cells,
                    value_cells,
                    head_dimension,
                    ..
                },
            token_key_ranges,
            output,
            ..
        } = self;

        let query_byte_count = checked_region_byte_count(
            &[
                token_count.get(),
                query_head_count.get(),
                head_dimension.get(),
            ],
            size_of::<u16>(),
        );
        let slot_byte_count = kv_cells.required_cell_byte_count();

        BufferRequirement {
            argument: KernelBufferArgument::AttendHeadsQueries,
            allocation: queries,
            required_byte_count: query_byte_count,
        }
        .ensure_satisfied()
        .and_then(|()| {
            BufferRequirement {
                argument: KernelBufferArgument::AttendHeadsQueryTiles,
                allocation: query_tiles,
                required_byte_count: checked_region_byte_count(
                    &[query_tile_count.get()],
                    size_of::<AttentionQueryTile>(),
                ),
            }
            .ensure_satisfied()
        })
        .and_then(|()| {
            BufferRequirement {
                argument: KernelBufferArgument::AttendHeadsOutput,
                allocation: output,
                required_byte_count: query_byte_count,
            }
            .ensure_satisfied()
        })
        .and_then(|()| {
            BufferRequirement {
                argument: KernelBufferArgument::AttendHeadsKeyCells,
                allocation: key_cells,
                required_byte_count: slot_byte_count,
            }
            .ensure_satisfied()
        })
        .and_then(|()| {
            BufferRequirement {
                argument: KernelBufferArgument::AttendHeadsValueCells,
                allocation: value_cells,
                required_byte_count: slot_byte_count,
            }
            .ensure_satisfied()
        })
        .and_then(|()| {
            token_key_ranges.ensure_buffers_satisfied(
                token_count,
                KernelBufferArgument::AttendHeadsPageTable,
                KernelBufferArgument::AttendHeadsTokenPageTableOffsets,
                KernelBufferArgument::AttendHeadsTokenPositions,
            )
        })
        .and_then(|()| {
            kv_cells.element.ensure_scale_buffers(
                KernelBufferArgument::AttendHeadsKeyScale,
                KernelBufferArgument::AttendHeadsValueScale,
            )
        })
    }

    fn ensure_shape(&self) -> Result<(), CudaKernelsError> {
        let &Self {
            query_head_count,
            kv_cells:
                KvCells {
                    key_value_head_count,
                    head_dimension,
                    ..
                },
            ..
        } = self;

        let query_head_count = query_head_count.get();
        let key_value_head_count = key_value_head_count.get();
        let head_dimension = head_dimension.get();

        head_dimension
            .checked_mul(ATTENTION_KEY_SLICE_COUNT)
            .is_some_and(|thread_count| thread_count <= MAX_THREADS_PER_BLOCK)
            .then_some(())
            .ok_or(CudaKernelsError::AttendHeadsKeySliceThreadsPastBlockLimit {
                head_dimension,
                key_slice_count: ATTENTION_KEY_SLICE_COUNT,
                max_threads_per_block: MAX_THREADS_PER_BLOCK,
            })
            .and_then(|()| {
                head_dimension
                    .is_multiple_of(THREADS_PER_WARP)
                    .then_some(())
                    .ok_or(CudaKernelsError::AttendHeadsHeadDimensionNotWholeWarps {
                        head_dimension,
                        threads_per_warp: THREADS_PER_WARP,
                    })
            })
            .and_then(|()| {
                (query_head_count <= MAX_GRID_BLOCK_COUNT_Y)
                    .then_some(())
                    .ok_or(CudaKernelsError::AttendHeadsQueryHeadCountPastGridLimit {
                        query_head_count,
                        max_grid_block_count_y: MAX_GRID_BLOCK_COUNT_Y,
                    })
            })
            .and_then(|()| {
                query_head_count
                    .is_multiple_of(key_value_head_count)
                    .then_some(())
                    .ok_or(
                        CudaKernelsError::AttendHeadsQueryHeadsNotGroupedByKeyValueHeads {
                            query_head_count,
                            key_value_head_count,
                        },
                    )
            })
    }
}

#[cfg(test)]
mod tests {
    use mist_attention_query_tile::attention_query_tile::AttentionQueryTile;

    use super::AttendHeads;

    #[test]
    fn segment_splits_into_full_tiles_with_the_shorter_remainder_last() {
        assert_eq!(
            AttendHeads::query_tiles_of_segment(3, 10).collect::<Vec<AttentionQueryTile>>(),
            vec![
                AttentionQueryTile {
                    first_token: 3,
                    token_count: 4,
                },
                AttentionQueryTile {
                    first_token: 7,
                    token_count: 4,
                },
                AttentionQueryTile {
                    first_token: 11,
                    token_count: 2,
                },
            ]
        );
    }
}
