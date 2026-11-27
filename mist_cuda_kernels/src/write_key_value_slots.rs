use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::buffer_requirement::BufferRequirement;
use crate::count_expression::CountExpression;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::kernel_buffer_argument::KernelBufferArgument;
use crate::key_value_slots::KeyValueSlots;

#[derive(Clone, Copy, Debug)]
pub struct WriteKeyValueSlots<TCount = NonZeroU32> {
    pub new_keys: CudaDeviceRegion,
    pub new_values: CudaDeviceRegion,
    pub token_slots: CudaDeviceRegion,
    pub token_count: TCount,
    pub key_value_slots: KeyValueSlots,
}

impl<TCount: CountExpression> WriteKeyValueSlots<TCount> {
    #[must_use]
    pub fn resolve(self, counts: TCount::Values) -> WriteKeyValueSlots {
        let Self {
            new_keys,
            new_values,
            token_slots,
            token_count,
            key_value_slots,
        } = self;

        WriteKeyValueSlots {
            new_keys,
            new_values,
            token_slots,
            token_count: token_count.resolve(counts),
            key_value_slots,
        }
    }
}

impl WriteKeyValueSlots {
    pub(crate) fn validate(&self) -> Result<(), CudaKernelsError> {
        let &Self {
            new_keys,
            new_values,
            token_slots,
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
        } = self;

        let token_count = token_count.get();
        let slot_count = slot_count.get();
        let slot_element_count = key_value_head_count
            .get()
            .saturating_mul(head_dimension.get());
        let new_byte_count =
            checked_region_byte_count(&[token_count, slot_element_count], size_of::<u16>());
        let slot_byte_count =
            checked_region_byte_count(&[slot_count, slot_element_count], size_of::<u16>());

        BufferRequirement {
            argument: KernelBufferArgument::WriteKeyValueSlotsNewKeys,
            allocation: new_keys,
            required_byte_count: new_byte_count,
        }
        .ensure_satisfied()
        .and_then(|()| {
            BufferRequirement {
                argument: KernelBufferArgument::WriteKeyValueSlotsNewValues,
                allocation: new_values,
                required_byte_count: new_byte_count,
            }
            .ensure_satisfied()
        })
        .and_then(|()| {
            BufferRequirement {
                argument: KernelBufferArgument::WriteKeyValueSlotsTokenSlots,
                allocation: token_slots,
                required_byte_count: checked_region_byte_count(&[token_count], size_of::<u32>()),
            }
            .ensure_satisfied()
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
