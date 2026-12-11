use mist_device_profile::device_profile::DeviceProfile;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;

use crate::cuda_backend_error::CudaBackendError;
use crate::reserved_cuda_backend::ReservedCudaBackend;

pub struct PlannedCudaBackend {
    pub reserved_backend: ReservedCudaBackend,
    pub capacity_plan: CapacityPlan,
}

impl PlannedCudaBackend {
    /// # Errors
    ///
    /// Returns [`CudaBackendError::CapacityNotPlanned`] when the device budget cannot hold the backend's fixed costs and one page-long request with its recurrent state.
    pub fn new(
        reserved_backend: ReservedCudaBackend,
        served_model_id: &'static str,
        declared_context_tokens: u64,
        device: &dyn DeviceProfile,
    ) -> Result<Self, CudaBackendError> {
        CapacityPlan::new(
            served_model_id,
            declared_context_tokens,
            device.memory_budget_bytes(),
            device.host_pinned_memory_budget_bytes(),
            &reserved_backend.fixed_memory.profile,
        )
        .map_err(CudaBackendError::CapacityNotPlanned)
        .map(|capacity_plan| Self {
            reserved_backend,
            capacity_plan,
        })
    }
}
