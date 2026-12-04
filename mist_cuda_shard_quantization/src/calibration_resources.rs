use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_gptq::cuda_gptq_workspace::CudaGptqWorkspace;
use mist_cuda_single_layer_streaming::activation_store_requests::ActivationStoreRequests;
use mist_cuda_single_layer_streaming::cuda_activation_store::CudaActivationStore;

use crate::cuda_calibration_statistics::CudaCalibrationStatistics;
use crate::cuda_shard_quantization_error::CudaShardQuantizationError;

#[derive(Debug)]
pub struct CalibrationResources {
    pub store_requests: ActivationStoreRequests,
    pub store: CudaActivationStore,
    pub statistics: CudaCalibrationStatistics,
    pub gptq: CudaGptqWorkspace,
}

impl CalibrationResources {
    /// # Errors
    ///
    /// Returns the [`CudaShardQuantizationError`] of device memory the device does not free.
    pub fn released(self, device: &CudaDevice) -> Result<(), CudaShardQuantizationError> {
        self.gptq
            .released(device)
            .map_err(CudaShardQuantizationError::GptqWorkspaceNotReleased)
            .and_then(|()| self.statistics.released(device))
            .and_then(|()| {
                self.store
                    .released(device)
                    .map_err(CudaShardQuantizationError::ActivationStoreNotReleased)
            })
    }

    /// # Errors
    ///
    /// Returns the [`CudaShardQuantizationError`] of device memory that does not fit u64 or that the budget cannot hold.
    pub fn single_layer_memory_budget_bytes(
        &self,
        memory_budget_bytes: u64,
    ) -> Result<u64, CudaShardQuantizationError> {
        [
            self.store.rows.byte_count,
            self.statistics.arena.byte_count,
            self.gptq.arena_byte_count(),
        ]
        .into_iter()
        .try_fold(0_u64, |total, byte_count| {
            u64::try_from(byte_count)
                .ok()
                .and_then(|byte_count| total.checked_add(byte_count))
        })
        .and_then(|calibration_byte_count| memory_budget_bytes.checked_sub(calibration_byte_count))
        .ok_or(CudaShardQuantizationError::BudgetCannotHoldCalibration {
            memory_budget_bytes,
        })
    }
}
