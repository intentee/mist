use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::qwen4_cuda_backend_error::Qwen4CudaBackendError;

/// Planned offset and byte length of one sub-region inside a static device arena.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ArenaSlicePlan {
    pub byte_offset: usize,
    pub byte_count: usize,
}

impl ArenaSlicePlan {
    pub fn carve(
        self,
        arena: &CudaDeviceRegion,
    ) -> Result<CudaDeviceRegion, Qwen4CudaBackendError> {
        arena
            .sub_region(self.byte_offset, self.byte_count)
            .map_err(Qwen4CudaBackendError::CudaDeviceRegion)
    }
}
