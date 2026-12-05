use mist_backend_cuda_tests::tiny_synthetic_shard::TinySyntheticShard;
use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_model_architecture::decoder_layout_and_tensor_schemas::DecoderLayoutAndTensorSchemas;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_safetensors_checkpoint_tests::written_shard::WrittenShard;
use mist_synthetic_safetensors_shard::safetensors_shard_contents::SafetensorsShardContents;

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
    /// Returns the [`CudaShardQuantizationTestsError`] of a source shard that cannot be derived, generated, written or validated.
    pub fn written() -> Result<Self, CudaShardQuantizationTestsError> {
        Self::written_with_edited_contents(Ok)
    }

    /// # Errors
    ///
    /// Returns the [`CudaShardQuantizationTestsError`] of a source shard that cannot be derived, generated, edited, written or validated.
    pub fn written_with_first_weight_infinite(
        tensor_name: &str,
    ) -> Result<Self, CudaShardQuantizationTestsError> {
        Self::written_with_edited_contents(|contents| {
            contents
                .with_row_replaced(tensor_name, 0, &Bf16Dtype.encode_from_f32(&[f32::INFINITY]))
                .map_err(CudaShardQuantizationTestsError::SourceShardContentsNotEdited)
        })
    }

    fn written_with_edited_contents(
        edited: impl FnOnce(
            SafetensorsShardContents,
        )
            -> Result<SafetensorsShardContents, CudaShardQuantizationTestsError>,
    ) -> Result<Self, CudaShardQuantizationTestsError> {
        let architecture = tiny_quantization_source_architecture();
        let decoder_layout_and_tensor_schemas = architecture
            .checked_decoder_layout_and_tensor_schemas()
            .ok_or(CudaShardQuantizationTestsError::SourceLayoutAndSchemasNotDerivable)?;
        let contents = TinySyntheticShard::calibrated_to_unit_activation_absmax()
            .contents_of(&decoder_layout_and_tensor_schemas)
            .map_err(CudaShardQuantizationTestsError::SourceShardContentsNotGenerated)
            .and_then(edited)?;
        let shard = WrittenShard::write(&contents)
            .map_err(CudaShardQuantizationTestsError::SourceShardNotWritten)?;
        let DecoderLayoutAndTensorSchemas { tensor_schemas, .. } =
            decoder_layout_and_tensor_schemas;
        let checkpoint = ValidatedSafetensorsCheckpoint::read_headers_and_validate(
            &tensor_schemas,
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
