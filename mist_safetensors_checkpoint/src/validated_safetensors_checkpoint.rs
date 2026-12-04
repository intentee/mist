use std::collections::BTreeMap;
use std::collections::btree_map::Entry;
use std::path::PathBuf;

use mist_tensor_schema::checkpoint_tensor_schemas::CheckpointTensorSchemas;
use mist_tensor_schema::tensor_schema::TensorSchema;
use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;

use crate::file_byte_range::FileByteRange;
use crate::located_tensor::LocatedTensor;
use crate::safetensors_checkpoint_error::SafetensorsCheckpointError;
use crate::safetensors_shard_header::SafetensorsShardHeader;
use crate::safetensors_tensor_entry::SafetensorsTensorEntry;

struct TensorEntryInShard<'headers> {
    shard_header: &'headers SafetensorsShardHeader,
    tensor_entry: &'headers SafetensorsTensorEntry,
}

impl TensorEntryInShard<'_> {
    fn validate_and_locate(
        &self,
        schema_entry: TensorSchemaEntry,
    ) -> Result<LocatedTensor, SafetensorsCheckpointError> {
        let SafetensorsTensorEntry {
            dtype,
            shape,
            data_offsets: [begin, end],
        } = self.tensor_entry;
        let shard_path = self.shard_header.shard_path.clone();
        let expected_dtype = schema_entry.dtype.safetensors_dtype().tag();

        if dtype != expected_dtype {
            return Err(SafetensorsCheckpointError::TensorDtypeMismatch {
                name: schema_entry.name,
                shard_path,
                expected: expected_dtype,
                found: dtype.clone(),
            });
        }

        if *shape != schema_entry.shape {
            return Err(SafetensorsCheckpointError::TensorShapeMismatch {
                name: schema_entry.name,
                shard_path,
                expected: schema_entry.shape,
                found: shape.clone(),
            });
        }

        let Some((byte_length, file_offset)) = end
            .checked_sub(*begin)
            .zip(self.shard_header.data_section_offset.checked_add(*begin))
        else {
            return Err(SafetensorsCheckpointError::TensorOffsetsInvalid {
                name: schema_entry.name,
                shard_path,
            });
        };
        let Some(expected_byte_length) = schema_entry.checked_storage_bytes() else {
            return Err(SafetensorsCheckpointError::TensorByteLengthExceedsU64 {
                name: schema_entry.name,
                shard_path,
            });
        };

        if expected_byte_length != byte_length {
            return Err(SafetensorsCheckpointError::TensorByteLengthMismatch {
                name: schema_entry.name,
                shard_path,
                expected: expected_byte_length,
                found: byte_length,
            });
        }

        let file_byte_length = self.shard_header.file_byte_length;

        if file_offset
            .checked_add(byte_length)
            .is_none_or(|data_end| data_end > file_byte_length)
        {
            return Err(SafetensorsCheckpointError::TensorDataBeyondShardEnd {
                name: schema_entry.name,
                shard_path,
                file_offset,
                byte_length,
                file_byte_length,
            });
        }

        Ok(LocatedTensor {
            schema_entry,
            shard_path,
            byte_range: FileByteRange {
                offset: file_offset,
                length: byte_length,
            },
        })
    }
}

#[derive(Clone, Debug)]
pub struct ValidatedSafetensorsCheckpoint {
    pub tensors: BTreeMap<String, LocatedTensor>,
}

impl ValidatedSafetensorsCheckpoint {
    /// # Errors
    ///
    /// Returns [`SafetensorsCheckpointError::TensorInBothCheckpoints`] when both checkpoints consume a tensor of one name.
    pub fn joined(
        self,
        Self {
            tensors: other_tensors,
        }: Self,
    ) -> Result<Self, SafetensorsCheckpointError> {
        other_tensors
            .into_iter()
            .try_fold(
                self,
                |Self { mut tensors }, (name, other_tensor)| match tensors.entry(name) {
                    Entry::Vacant(vacant) => {
                        vacant.insert(other_tensor);

                        Ok(Self { tensors })
                    }
                    Entry::Occupied(occupied) => {
                        let (name, tensor) = occupied.remove_entry();

                        Err(SafetensorsCheckpointError::TensorInBothCheckpoints {
                            name,
                            shard_path_in_first_checkpoint: tensor.shard_path,
                            shard_path_in_second_checkpoint: other_tensor.shard_path,
                        })
                    }
                },
            )
    }

    /// # Errors
    ///
    /// Returns a [`SafetensorsCheckpointError`] when a shard header cannot be read, or the stored tensors are not exactly the tensors the architecture consumes and ignores.
    pub fn read_headers_and_validate(
        checkpoint_tensor_schemas: &dyn CheckpointTensorSchemas,
        shard_paths: &[PathBuf],
    ) -> Result<Self, SafetensorsCheckpointError> {
        let shard_headers = shard_paths
            .iter()
            .map(|shard_path| SafetensorsShardHeader::read(shard_path))
            .collect::<Result<Vec<SafetensorsShardHeader>, SafetensorsCheckpointError>>()?;
        let mut index = BTreeMap::new();

        shard_headers.iter().try_for_each(|shard_header| {
            shard_header
                .tensor_entries
                .iter()
                .try_for_each(|(name, tensor_entry)| {
                    index
                        .insert(
                            name.as_str(),
                            TensorEntryInShard {
                                shard_header,
                                tensor_entry,
                            },
                        )
                        .map_or(Ok(()), |_| {
                            Err(SafetensorsCheckpointError::TensorInMultipleShards {
                                name: name.clone(),
                            })
                        })
                })
        })?;

        let consumed_schema = checkpoint_tensor_schemas
            .checked_consumed_tensor_schema()
            .ok_or(SafetensorsCheckpointError::ConsumedTensorSchemaArithmeticOverflow)?;
        let tensors = Self::take_and_validate(&mut index, consumed_schema, |name| {
            SafetensorsCheckpointError::ConsumedTensorMissing { name }
        })?;
        let ignored_schema = checkpoint_tensor_schemas
            .checked_ignored_tensor_schema()
            .ok_or(SafetensorsCheckpointError::IgnoredTensorSchemaArithmeticOverflow)?;

        Self::take_and_validate(&mut index, ignored_schema, |name| {
            SafetensorsCheckpointError::IgnoredTensorMissing { name }
        })?;

        index.first_key_value().map_or(
            Ok(Self { tensors }),
            |(name, TensorEntryInShard { shard_header, .. })| {
                Err(
                    SafetensorsCheckpointError::TensorNeitherConsumedNorIgnored {
                        name: (*name).to_owned(),
                        shard_path: shard_header.shard_path.clone(),
                    },
                )
            },
        )
    }

    /// # Errors
    ///
    /// Returns [`SafetensorsCheckpointError::TensorNotDeclaredConsumed`] when the checkpoint consumes no tensor of the name.
    pub fn tensor(&self, name: &str) -> Result<&LocatedTensor, SafetensorsCheckpointError> {
        self.tensors.get(name).ok_or_else(|| {
            SafetensorsCheckpointError::TensorNotDeclaredConsumed {
                name: name.to_owned(),
            }
        })
    }

    fn take_and_validate(
        index: &mut BTreeMap<&str, TensorEntryInShard<'_>>,
        TensorSchema { entries }: TensorSchema,
        missing: impl Fn(String) -> SafetensorsCheckpointError,
    ) -> Result<BTreeMap<String, LocatedTensor>, SafetensorsCheckpointError> {
        entries
            .into_iter()
            .map(|schema_entry| {
                index
                    .remove(schema_entry.name.as_str())
                    .ok_or_else(|| missing(schema_entry.name.clone()))
                    .and_then(|tensor_entry_in_shard| {
                        tensor_entry_in_shard.validate_and_locate(schema_entry)
                    })
                    .map(|located_tensor| {
                        (located_tensor.schema_entry.name.clone(), located_tensor)
                    })
            })
            .collect()
    }
}
