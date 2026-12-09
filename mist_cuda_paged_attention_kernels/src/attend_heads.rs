use std::num::NonZeroU32;

use mist_attention_query_tile::attention_query_tile::AttentionQueryTile;
use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_cuda_cubin_kernel_launcher::constants::MAX_GRID_BLOCK_COUNT_Y;
use mist_cuda_cubin_kernel_launcher::constants::THREADS_PER_WARP;
use mist_cuda_cubin_kernel_launcher::fixed_launch_shape::FixedLaunchShape;
use mist_cuda_cubin_kernel_launcher::grid_and_block_dimensions::GridAndBlockDimensions;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_cubin_kernel_launcher::row_tiling::RowTiling;
use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;

use crate::attention_kernel_choice::AttentionKernelChoice;
use crate::attention_key_splits::AttentionKeySplits;
use crate::attention_tiling::AttentionTiling;
use crate::constants::ATTENTION_TILING;
use crate::kv_cells::KvCells;
use crate::paged_attention_buffer_argument::PagedAttentionBufferArgument;
use crate::paged_attention_kernel::PagedAttentionKernel;
use crate::paged_attention_kernels_error::PagedAttentionKernelsError;
use crate::token_key_ranges::TokenKeyRanges;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AttendHeads<TCount = NonZeroU32> {
    pub queries: CudaDeviceRegion,
    pub query_head_count: NonZeroU32,
    pub token_count: TCount,
    pub query_tiles: CudaDeviceRegion,
    pub query_tile_count: TCount,
    pub kv_cells: KvCells,
    pub token_key_ranges: TokenKeyRanges<TCount>,
    pub scale: f64,
    pub key_splits: AttentionKeySplits<TCount>,
    pub output: CudaDeviceRegion,
}

impl<TCount: CountExpression> AttendHeads<TCount> {
    #[must_use]
    pub fn resolve(self, counts: &TCount::RoundCounts) -> AttendHeads {
        let Self {
            queries,
            query_head_count,
            token_count,
            query_tiles,
            query_tile_count,
            kv_cells,
            token_key_ranges,
            scale,
            key_splits,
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
            key_splits: key_splits.resolve(counts),
            output,
        }
    }
}

impl AttendHeads {
    #[must_use]
    pub fn key_split_count_of_position(position: u32) -> NonZeroU32 {
        NonZeroU32::MIN.saturating_add(position / ATTENTION_TILING.key_split_keys)
    }

    #[must_use]
    pub fn key_split_record_capacity(context_tokens: NonZeroU32) -> NonZeroU32 {
        Self::key_split_count_of_position(context_tokens.get().saturating_sub(1))
    }

    pub fn query_tiles_of_segment(
        first_token: u32,
        token_positions: impl IntoIterator<Item = u32>,
    ) -> Vec<AttentionQueryTile> {
        token_positions.into_iter().zip(first_token..).fold(
            Vec::new(),
            |mut query_tiles, (position, token)| {
                match query_tiles.last_mut() {
                    Some(query_tile)
                        if !position.is_multiple_of(ATTENTION_TILING.query_tile_max_tokens) =>
                    {
                        query_tile.token_count = query_tile.token_count.saturating_add(1);
                    }
                    _ => query_tiles.push(AttentionQueryTile {
                        first_token: token,
                        token_count: 1,
                    }),
                }

                query_tiles
            },
        )
    }

    pub(crate) fn fixed_launch_shape(&self) -> FixedLaunchShape {
        let &Self {
            query_head_count,
            kv_cells:
                KvCells {
                    key_value_head_count,
                    ..
                },
            ..
        } = self;

        FixedLaunchShape {
            block_count_y: key_value_head_count.get().saturating_mul(
                ATTENTION_TILING.row_blocks_per_query_tile_and_key_value_head(
                    ATTENTION_TILING.query_tile_max_tokens,
                    query_head_count,
                    key_value_head_count,
                ),
            ),
            threads_per_block: ATTENTION_TILING.warps.saturating_mul(THREADS_PER_WARP),
            row_tiling: RowTiling::Unavailable,
        }
    }

    pub(crate) fn planned_launch(
        &self,
        FixedLaunchShape {
            threads_per_block, ..
        }: FixedLaunchShape,
    ) -> PlannedKernelLaunch<PagedAttentionKernel> {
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
            key_splits:
                AttentionKeySplits {
                    key_split_thread_blocks_per_token,
                    ..
                },
            ..
        } = self;
        let block_count_x = query_tile_count
            .get()
            .saturating_mul(key_split_thread_blocks_per_token.get());

        if query_tile_count == token_count {
            PlannedKernelLaunch {
                kernel: element.decode_round_attention_kernel(),
                shape: GridAndBlockDimensions {
                    block_count_x,
                    block_count_y: key_value_head_count.get().saturating_mul(
                        ATTENTION_TILING.row_blocks_per_query_tile_and_key_value_head(
                            1,
                            query_head_count,
                            key_value_head_count,
                        ),
                    ),
                    threads_per_block,
                },
            }
        } else {
            let AttentionKernelChoice {
                kernel,
                row_blocks_per_thread_block,
            } = element.multi_token_tile_round_attention_kernel();

            PlannedKernelLaunch {
                kernel,
                shape: GridAndBlockDimensions {
                    block_count_x,
                    block_count_y: key_value_head_count.get().saturating_mul(
                        ATTENTION_TILING
                            .row_blocks_per_query_tile_and_key_value_head(
                                ATTENTION_TILING.query_tile_max_tokens,
                                query_head_count,
                                key_value_head_count,
                            )
                            .div_ceil(row_blocks_per_thread_block.get()),
                    ),
                    threads_per_block: threads_per_block
                        .saturating_mul(row_blocks_per_thread_block.get()),
                },
            }
        }
    }

    pub(crate) fn validate(&self) -> Result<(), PagedAttentionKernelsError> {
        self.ensure_shape().and_then(|()| self.ensure_buffers())
    }

    fn ensure_buffers(&self) -> Result<(), PagedAttentionKernelsError> {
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
                    key_value_head_count,
                    ..
                },
            token_key_ranges,
            key_splits,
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

        BufferArgumentRequiredBytes {
            argument: PagedAttentionBufferArgument::AttendHeadsQueries,
            allocation: queries,
            required_byte_count: query_byte_count,
        }
        .ensure_satisfied()
        .map_err(PagedAttentionKernelsError::BufferArgumentRejected)
        .and_then(|()| {
            BufferArgumentRequiredBytes {
                argument: PagedAttentionBufferArgument::AttendHeadsQueryTiles,
                allocation: query_tiles,
                required_byte_count: checked_region_byte_count(
                    &[query_tile_count.get()],
                    size_of::<AttentionQueryTile>(),
                ),
            }
            .ensure_satisfied()
            .map_err(PagedAttentionKernelsError::BufferArgumentRejected)
        })
        .and_then(|()| {
            BufferArgumentRequiredBytes {
                argument: PagedAttentionBufferArgument::AttendHeadsOutput,
                allocation: output,
                required_byte_count: query_byte_count,
            }
            .ensure_satisfied()
            .map_err(PagedAttentionKernelsError::BufferArgumentRejected)
        })
        .and_then(|()| {
            BufferArgumentRequiredBytes {
                argument: PagedAttentionBufferArgument::AttendHeadsKeyCells,
                allocation: key_cells,
                required_byte_count: slot_byte_count,
            }
            .ensure_satisfied()
            .map_err(PagedAttentionKernelsError::BufferArgumentRejected)
        })
        .and_then(|()| {
            BufferArgumentRequiredBytes {
                argument: PagedAttentionBufferArgument::AttendHeadsValueCells,
                allocation: value_cells,
                required_byte_count: slot_byte_count,
            }
            .ensure_satisfied()
            .map_err(PagedAttentionKernelsError::BufferArgumentRejected)
        })
        .and_then(|()| {
            token_key_ranges.ensure_buffers_satisfied(
                token_count,
                PagedAttentionBufferArgument::AttendHeadsPageTable,
                PagedAttentionBufferArgument::AttendHeadsTokenPageTableOffsets,
                PagedAttentionBufferArgument::AttendHeadsTokenPositions,
            )
        })
        .and_then(|()| {
            kv_cells.element.ensure_scale_buffers(
                PagedAttentionBufferArgument::AttendHeadsKeyScale,
                PagedAttentionBufferArgument::AttendHeadsValueScale,
            )
        })
        .and_then(|()| {
            key_splits.ensure_buffers(
                token_count,
                query_head_count,
                key_value_head_count,
                head_dimension,
            )
        })
    }

    fn ensure_shape(&self) -> Result<(), PagedAttentionKernelsError> {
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

        let head_dimension = head_dimension.get();
        let query_head_number = query_head_count.get();
        let key_value_head_number = key_value_head_count.get();
        let AttentionTiling {
            query_tile_max_tokens,
            max_head_dimension,
            warps,
            mma_columns,
            ..
        } = ATTENTION_TILING;

        (head_dimension <= max_head_dimension)
            .then_some(())
            .ok_or(
                PagedAttentionKernelsError::AttendHeadsHeadDimensionPastStagedMaximum {
                    head_dimension,
                    max_head_dimension,
                },
            )
            .and_then(|()| {
                head_dimension
                    .is_multiple_of(ATTENTION_TILING.head_dimension_granularity())
                    .then_some(())
                    .ok_or(
                        PagedAttentionKernelsError::AttendHeadsHeadDimensionNotMultipleOfWarpColumnTiles {
                            head_dimension,
                            warps,
                            mma_columns,
                            head_dimension_granularity: ATTENTION_TILING
                                .head_dimension_granularity(),
                        },
                    )
            })
            .and_then(|()| {
                query_head_number
                    .is_multiple_of(key_value_head_number)
                    .then_some(())
                    .ok_or(
                        PagedAttentionKernelsError::AttendHeadsQueryHeadsNotGroupedByKeyValueHeads {
                            query_head_count: query_head_number,
                            key_value_head_count: key_value_head_number,
                        },
                    )
            })
            .and_then(|()| {
                let row_blocks_per_query_tile_and_key_value_head = ATTENTION_TILING
                    .row_blocks_per_query_tile_and_key_value_head(
                        query_tile_max_tokens,
                        query_head_count,
                        key_value_head_count,
                    );

                (key_value_head_number.saturating_mul(row_blocks_per_query_tile_and_key_value_head)
                    <= MAX_GRID_BLOCK_COUNT_Y)
                    .then_some(())
                    .ok_or(PagedAttentionKernelsError::AttendHeadsRowBlocksPastGridLimit {
                        key_value_head_count: key_value_head_number,
                        row_blocks_per_query_tile_and_key_value_head,
                        max_grid_block_count_y: MAX_GRID_BLOCK_COUNT_Y,
                    })
            })
    }
}

impl<TCount> WithoutBuffers for AttendHeads<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            queries: self.queries.without_buffers(),
            query_tiles: self.query_tiles.without_buffers(),
            kv_cells: self.kv_cells.without_buffers(),
            token_key_ranges: self.token_key_ranges.without_buffers(),
            key_splits: self.key_splits.without_buffers(),
            output: self.output.without_buffers(),
            ..self
        }
    }
}

#[cfg(test)]
mod tests {
    use mist_attention_query_tile::attention_query_tile::AttentionQueryTile;

    use super::AttendHeads;

    #[test]
    fn segment_splits_into_tiles_at_positions_that_are_multiples_of_the_query_tile_max_tokens() {
        assert_eq!(
            AttendHeads::query_tiles_of_segment(3, 14..50),
            vec![
                AttentionQueryTile {
                    first_token: 3,
                    token_count: 2,
                },
                AttentionQueryTile {
                    first_token: 5,
                    token_count: 16,
                },
                AttentionQueryTile {
                    first_token: 21,
                    token_count: 16,
                },
                AttentionQueryTile {
                    first_token: 37,
                    token_count: 2,
                },
            ]
        );
    }
}
