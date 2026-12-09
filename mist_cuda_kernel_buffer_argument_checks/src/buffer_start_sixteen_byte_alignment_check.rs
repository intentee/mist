use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::constants::VECTOR_ACCESS_BYTES;

#[derive(Clone, Copy, Debug)]
pub struct BufferStartSixteenByteAlignmentCheck {
    pub buffer: CudaDeviceRegion,
}

impl BufferStartSixteenByteAlignmentCheck {
    #[must_use]
    pub const fn starts_on_sixteen_byte_boundary(self) -> bool {
        self.buffer
            .device_pointer
            .is_multiple_of(VECTOR_ACCESS_BYTES as u64)
    }
}
