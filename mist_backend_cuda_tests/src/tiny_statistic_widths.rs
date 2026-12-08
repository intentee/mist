use std::num::NonZeroU32;

use mist_backend_cuda::cuda_backend::CudaBackend;
use mist_cuda_forward_pass_builder::cuda_forward_pass_purpose::CudaForwardPassPurpose;
use mist_cuda_memory_layout::cuda_activation_store_and_kv_page_size::CudaActivationStoreAndKvPageSize;
use mist_model_architecture::model_architecture::ModelArchitecture;

use crate::cuda_backend_tests_error::CudaBackendTestsError;
use crate::tiny_calibration_statistics::TinyCalibrationStatistics;
use crate::tiny_model_served_then_unloaded::TinyModelServedThenUnloaded;
use crate::tiny_single_layer_backend::tiny_single_layer_backend;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TinyStatisticWidths {
    pub hidden: NonZeroU32,
    pub token_mixer_output_projection_input: NonZeroU32,
    pub down_projection_input: NonZeroU32,
}

impl TinyStatisticWidths {
    /// # Errors
    ///
    /// Returns the [`CudaBackendTestsError`] of a shard, device, store, statistics or single-layer backend that cannot be set up.
    pub fn statistics_backend_of_single_layer(
        self,
        architecture: &dyn ModelArchitecture,
        layer_index: usize,
    ) -> Result<CudaBackend, CudaBackendTestsError> {
        let TinyModelServedThenUnloaded {
            shard: _shard,
            model_weights,
            whole_model_bytes_per_kv_page,
            kernels,
            ..
        } = TinyModelServedThenUnloaded::served_and_unloaded(architecture)?;
        let store = usize::try_from(self.hidden.get())
            .map_err(CudaBackendTestsError::EmbeddingWidthExceedsUsize)
            .and_then(|hidden| {
                kernels
                    .device()
                    .allocate_memory(hidden.saturating_mul(size_of::<u16>()))
                    .map_err(CudaBackendTestsError::ActivationStoreNotAllocated)
            })?;
        let statistics = TinyCalibrationStatistics::zeroed(
            kernels.device(),
            self.hidden,
            self.token_mixer_output_projection_input,
            self.down_projection_input,
        )?;

        tiny_single_layer_backend(
            kernels,
            &model_weights,
            layer_index,
            NonZeroU32::MIN,
            CudaForwardPassPurpose::CalibrationStatistics {
                activation_store_and_kv_page_size: CudaActivationStoreAndKvPageSize {
                    activation_store: *store,
                    whole_model_bytes_per_kv_page,
                },
                statistics: statistics.regions(),
            },
        )
    }
}
