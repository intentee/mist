use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::buffer_requirement::BufferRequirement;
use crate::constants::MAX_GRID_BLOCK_COUNT_Y;
use crate::constants::MAX_THREADS_PER_BLOCK;
use crate::constants::THREADS_PER_WARP;
use crate::count_expression::CountExpression;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::kernel_buffer_argument::KernelBufferArgument;
use crate::key_value_slots::KeyValueSlots;
use crate::token_key_ranges::TokenKeyRanges;

#[derive(Clone, Copy, Debug)]
pub struct AttendHeads<TCount = NonZeroU32> {
    pub queries: CudaDeviceRegion,
    pub query_head_count: NonZeroU32,
    pub token_count: TCount,
    pub key_value_slots: KeyValueSlots,
    pub token_key_ranges: TokenKeyRanges<TCount>,
    pub scale: f64,
    pub output: CudaDeviceRegion,
}

impl<TCount: CountExpression> AttendHeads<TCount> {
    #[must_use]
    pub fn resolve(self, counts: TCount::Values) -> AttendHeads {
        let Self {
            queries,
            query_head_count,
            token_count,
            key_value_slots,
            token_key_ranges,
            scale,
            output,
        } = self;

        AttendHeads {
            queries,
            query_head_count,
            token_count: token_count.resolve(counts),
            key_value_slots,
            token_key_ranges: token_key_ranges.resolve(counts),
            scale,
            output,
        }
    }
}

impl AttendHeads {
    pub(crate) fn validate(&self) -> Result<(), CudaKernelsError> {
        self.ensure_shape().and_then(|()| self.ensure_buffers())
    }

    fn ensure_buffers(&self) -> Result<(), CudaKernelsError> {
        let &Self {
            queries,
            query_head_count,
            token_count,
            key_value_slots:
                KeyValueSlots {
                    key_slots,
                    value_slots,
                    slot_count,
                    key_value_head_count,
                    head_dimension,
                    ..
                },
            token_key_ranges:
                TokenKeyRanges {
                    page_table,
                    page_table_entry_count,
                    token_page_table_offsets,
                    token_positions,
                },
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
        let slot_byte_count = checked_region_byte_count(
            &[
                slot_count.get(),
                key_value_head_count.get(),
                head_dimension.get(),
            ],
            size_of::<u16>(),
        );
        let token_byte_count = checked_region_byte_count(&[token_count.get()], size_of::<u32>());

        BufferRequirement {
            argument: KernelBufferArgument::AttendHeadsQueries,
            allocation: queries,
            required_byte_count: query_byte_count,
        }
        .ensure_satisfied()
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
                argument: KernelBufferArgument::AttendHeadsKeySlots,
                allocation: key_slots,
                required_byte_count: slot_byte_count,
            }
            .ensure_satisfied()
        })
        .and_then(|()| {
            BufferRequirement {
                argument: KernelBufferArgument::AttendHeadsValueSlots,
                allocation: value_slots,
                required_byte_count: slot_byte_count,
            }
            .ensure_satisfied()
        })
        .and_then(|()| {
            BufferRequirement {
                argument: KernelBufferArgument::AttendHeadsPageTable,
                allocation: page_table,
                required_byte_count: checked_region_byte_count(
                    &[page_table_entry_count.get()],
                    size_of::<u32>(),
                ),
            }
            .ensure_satisfied()
        })
        .and_then(|()| {
            BufferRequirement {
                argument: KernelBufferArgument::AttendHeadsTokenPageTableOffsets,
                allocation: token_page_table_offsets,
                required_byte_count: token_byte_count,
            }
            .ensure_satisfied()
        })
        .and_then(|()| {
            BufferRequirement {
                argument: KernelBufferArgument::AttendHeadsTokenPositions,
                allocation: token_positions,
                required_byte_count: token_byte_count,
            }
            .ensure_satisfied()
        })
    }

    fn ensure_shape(&self) -> Result<(), CudaKernelsError> {
        let &Self {
            query_head_count,
            key_value_slots:
                KeyValueSlots {
                    key_value_head_count,
                    head_dimension,
                    ..
                },
            ..
        } = self;

        let query_head_count = query_head_count.get();
        let key_value_head_count = key_value_head_count.get();
        let head_dimension = head_dimension.get();

        (head_dimension <= MAX_THREADS_PER_BLOCK)
            .then_some(())
            .ok_or(CudaKernelsError::AttendHeadsHeadDimensionPastBlockLimit {
                head_dimension,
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
