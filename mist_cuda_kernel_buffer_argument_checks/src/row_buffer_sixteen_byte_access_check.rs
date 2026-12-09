use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::constants::VECTOR_ACCESS_BYTES;

#[derive(Clone, Copy, Debug)]
pub struct RowBufferSixteenByteAccessCheck {
    pub rows: CudaDeviceRegion,
    pub row_element_count: NonZeroU32,
    pub element_byte_count: usize,
}

impl RowBufferSixteenByteAccessCheck {
    #[must_use]
    pub fn admits_sixteen_byte_access(self) -> bool {
        let Self {
            rows: CudaDeviceRegion { device_pointer, .. },
            row_element_count,
            element_byte_count,
        } = self;

        device_pointer.is_multiple_of(u64::from(VECTOR_ACCESS_BYTES))
            && checked_region_byte_count(&[row_element_count.get()], element_byte_count)
                .is_some_and(|row_byte_count| {
                    row_byte_count.is_multiple_of(usize::from(VECTOR_ACCESS_BYTES))
                })
    }
}
