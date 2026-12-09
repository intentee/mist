use std::num::NonZeroU64;
use std::slice;

use mist_backend::backend::Backend;
use mist_backend_cuda::cuda_model_weights::CudaModelWeights;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_safetensors_checkpoint_tests::written_shard::WrittenShard;
use mist_synthetic_safetensors_shard::safetensors_shard_contents::SafetensorsShardContents;

use crate::cuda_backend_tests_error::CudaBackendTestsError;
use crate::tiny_cuda_backend::tiny_cuda_backend_of_decoder_and_contents;
use crate::tiny_decoder_layout_and_tensor_schemas::tiny_decoder_layout_and_tensor_schemas;
use crate::tiny_synthetic_shard::TinySyntheticShard;

pub struct TinyModelServedThenUnloaded {
    pub contents: SafetensorsShardContents,
    pub shard: WrittenShard,
    pub model_weights: CudaModelWeights,
    pub whole_model_bytes_per_kv_page: NonZeroU64,
    pub kernels: KernelFamilies,
}

impl TinyModelServedThenUnloaded {
    /// # Errors
    ///
    /// Returns the [`CudaBackendTestsError`] of a decoder, shard, device or serving backend that cannot be derived, written, set up or unloaded.
    pub fn served_and_unloaded(
        architecture: &dyn ModelArchitecture,
    ) -> Result<Self, CudaBackendTestsError> {
        let decoder_layout_and_tensor_schemas =
            tiny_decoder_layout_and_tensor_schemas(architecture)?;
        let contents = TinySyntheticShard::calibrated_to_unit_activation_absmax()
            .contents_of(&decoder_layout_and_tensor_schemas)?;
        let shard =
            WrittenShard::write(&contents).map_err(CudaBackendTestsError::ShardNotWritten)?;
        let checkpoint = ValidatedSafetensorsCheckpoint::read_headers_and_validate(
            &decoder_layout_and_tensor_schemas.tensor_schemas,
            slice::from_ref(&shard.path),
        )
        .map_err(CudaBackendTestsError::CheckpointNotValidated)?;
        let serving = tiny_cuda_backend_of_decoder_and_contents(
            &decoder_layout_and_tensor_schemas,
            &contents,
        )?;
        let whole_model_bytes_per_kv_page = serving.profile().memory_footprint.bytes_per_kv_page;
        let kernels = serving
            .unload()
            .map_err(CudaBackendTestsError::BackendNotClosed)?;

        Ok(Self {
            contents,
            shard,
            model_weights: CudaModelWeights {
                decoder_layout: decoder_layout_and_tensor_schemas.decoder_layout,
                checkpoint,
            },
            whole_model_bytes_per_kv_page,
            kernels,
        })
    }
}
