use std::path::PathBuf;
use std::slice;

use tempfile::TempDir;

use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;
use mist_safetensors_checkpoint::safetensors_tensor_entry::SafetensorsTensorEntry;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_synthetic_safetensors_shard::safetensors_shard_contents::SafetensorsShardContents;
use mist_synthetic_safetensors_shard::synthetic_safetensors_shard::SyntheticSafetensorsShard;
use mist_tensor_schema::checkpoint_tensor_schemas::CheckpointTensorSchemas;
use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;
use mist_written_temporary_file::written_temporary_file::WrittenTemporaryFile;

use crate::explicit_tensor::ExplicitTensor;
use crate::tiny_architecture_shard_contents::tiny_architecture_shard_contents;
use crate::validate_shards_against_tiny_qwen3_5_architecture::validate_shards_against_tiny_qwen3_5_architecture;
use crate::written_shard_error::WrittenShardError;

#[derive(Debug)]
pub struct WrittenShard {
    _directory: TempDir,
    pub path: PathBuf,
}

impl WrittenShard {
    /// # Errors
    ///
    /// Returns the [`WrittenShardError`] of contents that cannot be encoded or written.
    pub fn write(contents: &SafetensorsShardContents) -> Result<Self, WrittenShardError> {
        contents
            .encode()
            .map_err(WrittenShardError::ContentsNotEncodable)
            .and_then(|bytes| Self::write_bytes(&bytes))
    }

    /// # Errors
    ///
    /// Returns [`WrittenShardError::ShardNotWritable`] when the temporary directory or the shard file cannot be created.
    pub fn write_bytes(bytes: &[u8]) -> Result<Self, WrittenShardError> {
        WrittenTemporaryFile::write("model.safetensors", bytes)
            .map(|WrittenTemporaryFile { directory, path }| Self {
                _directory: directory,
                path,
            })
            .map_err(WrittenShardError::ShardNotWritable)
    }

    /// # Errors
    ///
    /// Returns the [`WrittenShardError`] of a synthetic shard of the schemas that cannot be generated, given the explicit values encoded in each tensor's dtype, or written.
    pub fn write_explicit(
        checkpoint_tensor_schemas: &dyn CheckpointTensorSchemas,
        tensors: &[ExplicitTensor],
    ) -> Result<Self, WrittenShardError> {
        let mut contents = SyntheticSafetensorsShard { seed: 1 }
            .generate_contents(checkpoint_tensor_schemas)
            .map_err(WrittenShardError::ContentsNotGenerated)?;

        let schema_entries: Vec<TensorSchemaEntry> = checkpoint_tensor_schemas
            .checked_consumed_tensor_schema()
            .zip(checkpoint_tensor_schemas.checked_ignored_tensor_schema())
            .map(|(consumed, ignored)| {
                consumed
                    .entries
                    .into_iter()
                    .chain(ignored.entries)
                    .collect()
            })
            .ok_or(WrittenShardError::ExplicitSchemaArithmeticOverflow)?;

        for ExplicitTensor { name, values } in tensors {
            let encoded_values = schema_entries
                .iter()
                .find(
                    |TensorSchemaEntry {
                         name: entry_name, ..
                     }| entry_name == name,
                )
                .map(|TensorSchemaEntry { dtype, .. }| dtype.encode_from_f32(values))
                .ok_or_else(|| WrittenShardError::ExplicitTensorNotInShard {
                    name: name.clone(),
                })?;
            let SafetensorsTensorEntry {
                data_offsets: [begin, _],
                ..
            } = contents
                .header
                .get(name)
                .cloned()
                .ok_or_else(|| WrittenShardError::ExplicitTensorNotInShard { name: name.clone() })
                .and_then(|entry| {
                    serde_json::from_value(entry)
                        .map_err(WrittenShardError::ExplicitTensorEntryNotParsable)
                })?;
            let begin = usize::try_from(begin)
                .map_err(WrittenShardError::ExplicitTensorOffsetExceedsUsize)?;

            for (slot, byte) in contents.data.iter_mut().skip(begin).zip(encoded_values) {
                *slot = byte;
            }
        }

        Self::write(&contents)
    }

    /// # Errors
    ///
    /// Returns the [`WrittenShardError`] of tiny Qwen3.5 contents that cannot be generated, encoded or written.
    pub fn write_tiny_qwen3_5_synthetic_shard() -> Result<Self, WrittenShardError> {
        tiny_architecture_shard_contents()
            .map_err(WrittenShardError::ContentsNotGenerated)
            .and_then(|contents| Self::write(&contents))
    }

    /// # Errors
    ///
    /// Returns the [`SafetensorsCheckpointError`] of a shard that is not a valid checkpoint of the tiny Qwen3.5 architecture.
    pub fn validate_against_tiny_qwen3_5_architecture(
        &self,
    ) -> Result<ValidatedSafetensorsCheckpoint, SafetensorsCheckpointError> {
        validate_shards_against_tiny_qwen3_5_architecture(slice::from_ref(&self.path))
    }
}
