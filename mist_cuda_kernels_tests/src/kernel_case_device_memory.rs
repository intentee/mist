use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_device_allocation::CudaDeviceAllocation;
use mist_dtype::dtype::Dtype;

use crate::cuda_kernels_tests_error::CudaKernelsTestsError;

#[derive(Clone, Copy, Debug)]
pub struct KernelCaseDeviceMemory<'device> {
    pub device: &'device CudaDevice,
}

impl KernelCaseDeviceMemory<'_> {
    /// # Errors
    ///
    /// Returns [`CudaKernelsTestsError::DeviceMemoryNotAllocated`] when the device cannot allocate the bytes.
    pub fn allocated(
        self,
        byte_count: usize,
    ) -> Result<CudaDeviceAllocation, CudaKernelsTestsError> {
        self.device
            .allocate_memory(byte_count)
            .map_err(CudaKernelsTestsError::DeviceMemoryNotAllocated)
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsTestsError`] of device memory that cannot be read or of bytes that are not whole values of the dtype.
    pub fn downloaded(
        self,
        allocation: &CudaDeviceAllocation,
        dtype: &dyn Dtype,
    ) -> Result<Vec<f64>, CudaKernelsTestsError> {
        self.downloaded_bytes(allocation).and_then(|bytes| {
            dtype
                .decode_to_f64(&bytes)
                .ok_or(CudaKernelsTestsError::DownloadedByteCountNotDtypeMultiple)
        })
    }

    /// # Errors
    ///
    /// Returns [`CudaKernelsTestsError::DeviceMemoryNotRead`] when the device memory cannot be read.
    pub fn downloaded_bytes(
        self,
        allocation: &CudaDeviceAllocation,
    ) -> Result<Vec<u8>, CudaKernelsTestsError> {
        let mut bytes = vec![0_u8; allocation.byte_count];

        self.device
            .copy_from_device(allocation, 0, &mut bytes)
            .map_err(CudaKernelsTestsError::DeviceMemoryNotRead)
            .map(|()| bytes)
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsTestsError`] of device memory that cannot be read or of bytes that are not whole `u32` values.
    pub fn downloaded_u32s(
        self,
        allocation: &CudaDeviceAllocation,
    ) -> Result<Vec<u32>, CudaKernelsTestsError> {
        self.downloaded_bytes(allocation).and_then(|bytes| {
            let (words, remainder) = bytes.as_chunks::<4>();

            remainder
                .is_empty()
                .then(|| words.iter().map(|&word| u32::from_le_bytes(word)).collect())
                .ok_or(CudaKernelsTestsError::DownloadedByteCountNotDtypeMultiple)
        })
    }

    /// # Errors
    ///
    /// Returns [`CudaKernelsTestsError::DeviceMemoryNotRead`] when the device cannot allocate or write the bytes.
    pub fn uploaded(self, bytes: &[u8]) -> Result<CudaDeviceAllocation, CudaKernelsTestsError> {
        self.allocated(bytes.len()).and_then(|allocation| {
            self.device
                .copy_to_device(&allocation, 0, bytes)
                .map(|()| allocation)
                .map_err(CudaKernelsTestsError::DeviceMemoryNotWritten)
        })
    }
}
