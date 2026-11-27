use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::buffer_requirement::BufferRequirement;
use crate::constants::MAX_GRID_BLOCK_COUNT_Y;
use crate::constants::MAX_THREADS_PER_BLOCK;
use crate::count_expression::CountExpression;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::kernel_buffer_argument::KernelBufferArgument;
use crate::key_value_slots::KeyValueSlots;
use crate::token_key_ranges::TokenKeyRanges;

#[derive(Clone, Copy, Debug)]
pub struct WriteKeyValueSlots<TCount = NonZeroU32> {
    pub new_keys: CudaDeviceRegion,
    pub new_values: CudaDeviceRegion,
    pub token_count: TCount,
    pub key_value_slots: KeyValueSlots,
    pub token_key_ranges: TokenKeyRanges<TCount>,
}

impl<TCount: CountExpression> WriteKeyValueSlots<TCount> {
    #[must_use]
    pub fn resolve(self, counts: TCount::Counts) -> WriteKeyValueSlots {
        let Self {
            new_keys,
            new_values,
            token_count,
            key_value_slots,
            token_key_ranges,
        } = self;

        WriteKeyValueSlots {
            new_keys,
            new_values,
            token_count: token_count.resolve(counts),
            key_value_slots,
            token_key_ranges: token_key_ranges.resolve(counts),
        }
    }
}

impl WriteKeyValueSlots {
    pub(crate) fn validate(&self) -> Result<(), CudaKernelsError> {
        let &Self {
            new_keys,
            new_values,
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
            token_key_ranges,
        } = self;

        let key_value_head_count = key_value_head_count.get();
        let head_dimension = head_dimension.get();
        let slot_element_count = key_value_head_count.saturating_mul(head_dimension);
        let new_byte_count =
            checked_region_byte_count(&[token_count.get(), slot_element_count], size_of::<u16>());
        let slot_byte_count =
            checked_region_byte_count(&[slot_count.get(), slot_element_count], size_of::<u16>());

        (head_dimension <= MAX_THREADS_PER_BLOCK)
            .then_some(())
            .ok_or(
                CudaKernelsError::WriteKeyValueSlotsHeadDimensionPastBlockLimit {
                    head_dimension,
                    max_threads_per_block: MAX_THREADS_PER_BLOCK,
                },
            )
            .and_then(|()| {
                (key_value_head_count <= MAX_GRID_BLOCK_COUNT_Y)
                    .then_some(())
                    .ok_or(
                        CudaKernelsError::WriteKeyValueSlotsKeyValueHeadCountPastGridLimit {
                            key_value_head_count,
                            max_grid_block_count_y: MAX_GRID_BLOCK_COUNT_Y,
                        },
                    )
            })
            .and_then(|()| {
                BufferRequirement {
                    argument: KernelBufferArgument::WriteKeyValueSlotsNewKeys,
                    allocation: new_keys,
                    required_byte_count: new_byte_count,
                }
                .ensure_satisfied()
            })
            .and_then(|()| {
                BufferRequirement {
                    argument: KernelBufferArgument::WriteKeyValueSlotsNewValues,
                    allocation: new_values,
                    required_byte_count: new_byte_count,
                }
                .ensure_satisfied()
            })
            .and_then(|()| {
                token_key_ranges.ensure_buffers_satisfied(
                    token_count,
                    KernelBufferArgument::WriteKeyValueSlotsPageTable,
                    KernelBufferArgument::WriteKeyValueSlotsTokenPageTableOffsets,
                    KernelBufferArgument::WriteKeyValueSlotsTokenPositions,
                )
            })
            .and_then(|()| {
                BufferRequirement {
                    argument: KernelBufferArgument::WriteKeyValueSlotsKeySlots,
                    allocation: key_slots,
                    required_byte_count: slot_byte_count,
                }
                .ensure_satisfied()
            })
            .and_then(|()| {
                BufferRequirement {
                    argument: KernelBufferArgument::WriteKeyValueSlotsValueSlots,
                    allocation: value_slots,
                    required_byte_count: slot_byte_count,
                }
                .ensure_satisfied()
            })
    }
}
