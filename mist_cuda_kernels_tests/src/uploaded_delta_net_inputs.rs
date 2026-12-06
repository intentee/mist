use mist_cuda_driver_api::cuda_device_allocation::CudaDeviceAllocation;
use mist_cuda_kernels::convolve_delta_net_inputs_and_derive_chunk_coefficients::ConvolveDeltaNetInputsAndDeriveChunkCoefficients;

use crate::cuda_kernels_tests_error::CudaKernelsTestsError;
use crate::kernel_case_device_memory::KernelCaseDeviceMemory;

#[derive(Debug)]
pub struct UploadedDeltaNetInputs {
    pub arguments: ConvolveDeltaNetInputsAndDeriveChunkCoefficients,
    pub observed_allocations: Vec<CudaDeviceAllocation>,
}

impl UploadedDeltaNetInputs {
    /// # Errors
    ///
    /// Returns [`CudaKernelsTestsError::DeviceMemoryNotRead`] when an output or the recurrent states cannot be read.
    pub fn observed_bytes(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
    ) -> Result<Vec<u8>, CudaKernelsTestsError> {
        self.observed_allocations
            .iter()
            .map(|allocation| case_device_memory.downloaded_bytes(allocation))
            .collect::<Result<Vec<Vec<u8>>, CudaKernelsTestsError>>()
            .map(|observations| observations.concat())
    }
}
