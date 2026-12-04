use std::num::NonZeroU32;

use mist_backend::backend::Backend;
use mist_backend_cuda::cuda_backend::CudaBackend;
use mist_backend_cuda::cuda_forward_pass_purpose::CudaForwardPassPurpose;
use mist_backend_cuda::cuda_model_weights::CudaModelWeights;
use mist_cuda_memory_layout::cuda_activation_store_and_kv_page_size::CudaActivationStoreAndKvPageSize;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_safetensors_checkpoint_tests::written_shard::WrittenShard;

use crate::cuda_backend_tests_error::CudaBackendTestsError;
use crate::tiny_calibration_statistics::TinyCalibrationStatistics;
use crate::tiny_cuda_backend::tiny_cuda_backend_of_contents;
use crate::tiny_single_layer_backend::tiny_single_layer_backend;
use crate::tiny_synthetic_shard::TinySyntheticShard;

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
        let contents =
            TinySyntheticShard::calibrated_to_unit_activation_absmax().contents(architecture)?;
        let shard =
            WrittenShard::write(&contents).map_err(CudaBackendTestsError::ShardNotWritten)?;
        let model_weights =
            ValidatedSafetensorsCheckpoint::read_headers_and_validate(architecture, &[shard.path])
                .map_err(CudaBackendTestsError::CheckpointNotValidated)
                .and_then(|checkpoint| {
                    CudaModelWeights::of_architecture(architecture, checkpoint)
                        .map_err(CudaBackendTestsError::ModelWeightsNotDescribable)
                })?;
        let serving = tiny_cuda_backend_of_contents(architecture, &contents)?;
        let whole_model_bytes_per_kv_page = serving.profile().memory_footprint.bytes_per_kv_page;
        let kernels = serving
            .unload()
            .map_err(CudaBackendTestsError::BackendNotClosed)?;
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
                placement: CudaActivationStoreAndKvPageSize {
                    activation_store: *store,
                    whole_model_bytes_per_kv_page,
                },
                statistics: statistics.regions(),
            },
        )
    }
}
