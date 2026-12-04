use mist_backend_cuda_tests::tiny_synthetic_shard::TinySyntheticShard;
use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_safetensors_checkpoint_tests::written_shard::WrittenShard;

use crate::cuda_shard_quantization_tests_error::CudaShardQuantizationTestsError;
use crate::tiny_quantization_source_architecture::tiny_quantization_source_architecture;

pub struct TinyQuantizationSource {
    pub architecture: Qwen3_5Architecture,
    pub shard: WrittenShard,
    pub checkpoint: ValidatedSafetensorsCheckpoint,
}

impl TinyQuantizationSource {
    /// # Errors
    ///
    /// Returns the [`CudaShardQuantizationTestsError`] of a source shard that cannot be generated, written or validated.
    pub fn written() -> Result<Self, CudaShardQuantizationTestsError> {
        let architecture = tiny_quantization_source_architecture();
        let shard = TinySyntheticShard::calibrated_to_unit_activation_absmax()
            .contents(&architecture)
            .map_err(CudaShardQuantizationTestsError::SourceShardContentsNotGenerated)
            .and_then(|contents| {
                WrittenShard::write(&contents)
                    .map_err(CudaShardQuantizationTestsError::SourceShardNotWritten)
            })?;
        let checkpoint = ValidatedSafetensorsCheckpoint::read_headers_and_validate(
            &architecture,
            std::slice::from_ref(&shard.path),
        )
        .map_err(CudaShardQuantizationTestsError::SourceCheckpointNotValidated)?;

        Ok(Self {
            architecture,
            shard,
            checkpoint,
        })
    }
}
