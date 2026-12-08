use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_device_allocation::CudaDeviceAllocation;
use mist_cuda_forward_pass_builder::cuda_projection_input_statistic_regions::CudaProjectionInputStatisticRegions;

use crate::cuda_backend_tests_error::CudaBackendTestsError;

#[derive(Debug)]
pub struct TinyInputStatistics {
    pub gram: CudaDeviceAllocation,
    pub absolute_maximum: CudaDeviceAllocation,
}

impl TinyInputStatistics {
    /// # Errors
    ///
    /// Returns the [`CudaBackendTestsError`] of statistics the device cannot allocate or zero.
    pub fn zeroed(device: &CudaDevice, width: NonZeroU32) -> Result<Self, CudaBackendTestsError> {
        checked_region_byte_count(&[width.get(), width.get()], size_of::<f64>())
            .ok_or(CudaBackendTestsError::StatisticsByteCountOverflow { width })
            .and_then(|gram_byte_count| {
                Self::zeroed_allocation(device, gram_byte_count).and_then(|gram| {
                    Self::zeroed_allocation(device, size_of::<f32>()).map(|absolute_maximum| Self {
                        gram,
                        absolute_maximum,
                    })
                })
            })
    }

    #[must_use]
    pub fn regions(&self) -> CudaProjectionInputStatisticRegions {
        CudaProjectionInputStatisticRegions {
            gram: *self.gram,
            absolute_maximum: *self.absolute_maximum,
        }
    }

    /// # Errors
    ///
    /// Returns [`CudaBackendTestsError::StatisticsNotAllocated`] or [`CudaBackendTestsError::StatisticsNotZeroed`] when the device cannot allocate or zero the bytes.
    pub fn zeroed_allocation(
        device: &CudaDevice,
        byte_count: usize,
    ) -> Result<CudaDeviceAllocation, CudaBackendTestsError> {
        device
            .allocate_memory(byte_count)
            .map_err(CudaBackendTestsError::StatisticsNotAllocated)
            .and_then(|allocation| {
                device
                    .zero_memory(&allocation)
                    .map(|()| allocation)
                    .map_err(CudaBackendTestsError::StatisticsNotZeroed)
            })
    }
}
