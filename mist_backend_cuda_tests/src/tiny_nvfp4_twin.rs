use mist_decoder_layout::nvfp4_projection_weights::Nvfp4ProjectionWeights;
use mist_decoder_layout::projection_format::ProjectionFormat;
use mist_decoder_layout::projection_layout::ProjectionLayout;
use mist_decoder_layout::projection_weights::ProjectionWeights;
use mist_decoder_layout::unquantized_projection_weights::UnquantizedProjectionWeights;
use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_architecture_qwen3_5::qwen3_5_checkpoint_weight_dtypes::Qwen3_5CheckpointWeightDtypes;
use mist_model_architecture_qwen3_5::qwen3_5_projection_formats::Qwen3_5ProjectionFormats;
use mist_model_architecture_qwen3_5_tests::tiny_nvfp4_qwen3_5_architecture::tiny_nvfp4_qwen3_5_architecture;
use mist_nvfp4_reference::nvfp4_rows::Nvfp4Rows;
use mist_synthetic_safetensors_shard::safetensors_shard_contents::SafetensorsShardContents;
use mist_synthetic_safetensors_shard::synthetic_safetensors_shard::SyntheticSafetensorsShard;
use mist_tensor_schema::checkpoint_tensor_schemas::CheckpointTensorSchemas;
use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;

use crate::cuda_backend_tests_error::CudaBackendTestsError;

pub struct TinyNvfp4Twin {
    pub nvfp4_architecture: Qwen3_5Architecture,
    pub nvfp4_contents: SafetensorsShardContents,
    pub bf16_architecture: Qwen3_5Architecture,
    pub bf16_contents: SafetensorsShardContents,
}

impl TinyNvfp4Twin {
    /// # Errors
    ///
    /// Returns the [`CudaBackendTestsError`] of a shard that cannot be generated or read, of a layout that cannot be derived, or of NVFP4 weights that cannot be decompressed.
    pub fn generate() -> Result<Self, CudaBackendTestsError> {
        let nvfp4_architecture = tiny_nvfp4_qwen3_5_architecture();
        let bf16_architecture = Qwen3_5Architecture {
            checkpoint_weight_dtypes: Qwen3_5CheckpointWeightDtypes {
                projection_formats: Qwen3_5ProjectionFormats {
                    full_attention: ProjectionFormat::Unquantized,
                    linear_attention: ProjectionFormat::Unquantized,
                    linear_attention_decay_and_beta: ProjectionFormat::Unquantized,
                },
                ..nvfp4_architecture.checkpoint_weight_dtypes
            },
            ..nvfp4_architecture
        };
        let nvfp4_contents = SyntheticSafetensorsShard { seed: 1 }
            .generate_contents(&nvfp4_architecture)
            .map_err(CudaBackendTestsError::ShardNotGenerated)?;
        let shared_tensors_copied = bf16_architecture
            .checked_consumed_tensor_schema()
            .ok_or(CudaBackendTestsError::DecoderLayoutNotDerivable)?
            .entries
            .into_iter()
            .filter(|TensorSchemaEntry { name, .. }| nvfp4_contents.header.contains_key(name))
            .try_fold(
                SyntheticSafetensorsShard { seed: 1 }
                    .generate_contents(&bf16_architecture)
                    .map_err(CudaBackendTestsError::ShardNotGenerated)?,
                |bf16_contents, TensorSchemaEntry { name, .. }| {
                    nvfp4_contents
                        .tensor_bytes(&name)
                        .and_then(|bytes| bf16_contents.with_row_replaced(&name, 0, bytes))
                        .map_err(CudaBackendTestsError::ShardNotGenerated)
                },
            )?;
        let nvfp4_layout = nvfp4_architecture
            .checked_decoder_layout()
            .ok_or(CudaBackendTestsError::DecoderLayoutNotDerivable)?;
        let bf16_layout = bf16_architecture
            .checked_decoder_layout()
            .ok_or(CudaBackendTestsError::DecoderLayoutNotDerivable)?;
        let bf16_contents = nvfp4_layout
            .projections()
            .into_iter()
            .zip(bf16_layout.projections())
            .try_fold(
                shared_tensors_copied,
                |bf16_contents, projections| match projections {
                    (
                        ProjectionLayout {
                            weights: ProjectionWeights::Nvfp4(nvfp4_weights),
                            shape,
                        },
                        ProjectionLayout {
                            weights:
                                ProjectionWeights::Unquantized(UnquantizedProjectionWeights {
                                    tensor_name,
                                    ..
                                }),
                            ..
                        },
                    ) => Self::decompressed_bf16_bytes(
                        &nvfp4_contents,
                        nvfp4_weights,
                        shape.input_width.get(),
                    )
                    .and_then(|bytes| {
                        bf16_contents
                            .with_row_replaced(tensor_name, 0, &bytes)
                            .map_err(CudaBackendTestsError::ShardNotGenerated)
                    }),
                    _ => Ok(bf16_contents),
                },
            )?;

        Ok(Self {
            nvfp4_architecture,
            nvfp4_contents,
            bf16_architecture,
            bf16_contents,
        })
    }

    fn decompressed_bf16_bytes(
        nvfp4_contents: &SafetensorsShardContents,
        nvfp4_weights: &Nvfp4ProjectionWeights,
        input_column_count: u32,
    ) -> Result<Vec<u8>, CudaBackendTestsError> {
        let bytes_of = |name: String| {
            nvfp4_contents
                .tensor_bytes(&name)
                .map(<[u8]>::to_vec)
                .map_err(CudaBackendTestsError::ShardNotGenerated)
        };
        let global_scale = bytes_of(nvfp4_weights.global_scale_tensor_name())?;

        Nvfp4Rows {
            packed_rows: bytes_of(nvfp4_weights.packed_tensor_name())?,
            block_scale_rows: bytes_of(nvfp4_weights.block_scale_tensor_name())?,
            global_scale: <[u8; 4]>::try_from(global_scale.as_slice())
                .map(f32::from_le_bytes)
                .map_err(CudaBackendTestsError::Nvfp4GlobalScaleNotSingleF32)?,
            input_column_count: usize::try_from(input_column_count)
                .map_err(CudaBackendTestsError::EmbeddingWidthExceedsUsize)?,
        }
        .decompressed_values()
        .map(|values| Bf16Dtype.encode_from_f32(&values))
        .ok_or(CudaBackendTestsError::Nvfp4WeightNotDecompressed)
    }
}
