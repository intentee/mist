use mist_cuda_driver_api::cuda_device_allocation::CudaDeviceAllocation;
use mist_cuda_gated_delta_rule_kernels::derive_delta_rule_inputs::DeriveDeltaRuleInputs;

use crate::cuda_kernels_tests_error::CudaKernelsTestsError;
use crate::kernel_case_device_memory::KernelCaseDeviceMemory;

#[derive(Debug)]
pub struct UploadedDeltaRuleInputCase {
    pub arguments: DeriveDeltaRuleInputs,
    pub compared_allocations: Vec<CudaDeviceAllocation>,
}

impl UploadedDeltaRuleInputCase {
    /// # Errors
    ///
    /// Returns [`CudaKernelsTestsError::DeviceMemoryNotRead`] when an output or the recurrent states cannot be read.
    pub fn compared_bytes(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
    ) -> Result<Vec<u8>, CudaKernelsTestsError> {
        self.compared_allocations
            .iter()
            .map(|allocation| case_device_memory.downloaded_bytes(allocation))
            .collect::<Result<Vec<Vec<u8>>, CudaKernelsTestsError>>()
            .map(|observations| observations.concat())
    }
}
