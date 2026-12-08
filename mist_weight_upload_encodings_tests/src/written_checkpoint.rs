use std::fs;
use std::path::Path;

use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_synthetic_safetensors_shard::safetensors_shard_contents::SafetensorsShardContents;
use mist_synthetic_safetensors_shard::synthetic_safetensors_shard::SyntheticSafetensorsShard;
use mist_tensor_schema::consumed_and_ignored_tensor_schemas::ConsumedAndIgnoredTensorSchemas;
use mist_tensor_schema::tensor_schema::TensorSchema;

use crate::written_checkpoint_error::WrittenCheckpointError;
use crate::written_tensor::WrittenTensor;

/// Writes `tensors` into one safetensors shard at `shard_path` and validates the shard against them.
///
/// # Errors
///
/// Returns the [`WrittenCheckpointError`] of a shard that cannot be generated, filled with the tensors' bytes, encoded, written or validated.
pub fn written_checkpoint(
    shard_path: &Path,
    tensors: &[WrittenTensor],
) -> Result<ValidatedSafetensorsCheckpoint, WrittenCheckpointError> {
    let schemas = ConsumedAndIgnoredTensorSchemas {
        consumed: TensorSchema {
            entries: tensors
                .iter()
                .map(|WrittenTensor { schema_entry, .. }| schema_entry.clone())
                .collect(),
        },
        ignored: TensorSchema {
            entries: Vec::new(),
        },
    };

    SyntheticSafetensorsShard { seed: 0 }
        .generate_contents(&schemas)
        .map_err(WrittenCheckpointError::ShardNotGenerated)
        .and_then(|generated| {
            tensors.iter().try_fold(
                generated,
                |contents: SafetensorsShardContents,
                 WrittenTensor {
                     schema_entry,
                     bytes,
                 }| {
                    contents
                        .with_row_replaced(&schema_entry.name, 0, bytes)
                        .map_err(WrittenCheckpointError::TensorBytesNotWritten)
                },
            )
        })
        .and_then(|contents| {
            contents
                .encode()
                .map_err(WrittenCheckpointError::ShardNotEncoded)
        })
        .and_then(|encoded| {
            fs::write(shard_path, encoded).map_err(WrittenCheckpointError::ShardNotWritten)
        })
        .and_then(|()| {
            ValidatedSafetensorsCheckpoint::read_headers_and_validate(
                &schemas,
                &[shard_path.to_path_buf()],
            )
            .map_err(WrittenCheckpointError::CheckpointNotValidated)
        })
}
