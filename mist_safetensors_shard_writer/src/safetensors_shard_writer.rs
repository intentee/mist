use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fs::File;
use std::io;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::path::PathBuf;

use serde_json::Map;
use serde_json::Value;

use mist_dtype::dtype::Dtype;
use mist_safetensors_checkpoint::safetensors_tensor_entry::SafetensorsTensorEntry;
use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;

use crate::length_prefixed_safetensors_header::length_prefixed_safetensors_header;
use crate::safetensors_shard_writer_error::SafetensorsShardWriterError;

#[derive(Clone, Copy, Debug)]
struct PlannedTensor {
    data_offset: u64,
    byte_count: u64,
    dtype: &'static dyn Dtype,
    written: bool,
}

#[derive(Debug)]
struct PlannedShard {
    entries: Map<String, Value>,
    tensors: BTreeMap<String, PlannedTensor>,
    data_byte_count: u64,
}

impl PlannedShard {
    fn with_tensor(
        mut self,
        planned_tensor: &TensorSchemaEntry,
    ) -> Result<Self, SafetensorsShardWriterError> {
        let name = planned_tensor.name.clone();

        planned_tensor
            .checked_storage_bytes()
            .ok_or_else(|| SafetensorsShardWriterError::TensorStorageBytesOverflow {
                name: name.clone(),
            })
            .and_then(|byte_count| {
                self.data_byte_count
                    .checked_add(byte_count)
                    .ok_or_else(|| SafetensorsShardWriterError::DataOffsetOverflow {
                        name: name.clone(),
                    })
                    .and_then(|data_end| {
                        serde_json::to_value(SafetensorsTensorEntry {
                            dtype: planned_tensor.dtype.safetensors_dtype().tag().to_owned(),
                            shape: planned_tensor.shape.clone(),
                            data_offsets: [self.data_byte_count, data_end],
                        })
                        .map_err(SafetensorsShardWriterError::TensorEntryNotSerialized)
                        .and_then(|entry| {
                            if self.entries.insert(name.clone(), entry).is_some() {
                                Err(SafetensorsShardWriterError::TensorPlannedTwice { name })
                            } else {
                                self.tensors.insert(
                                    name,
                                    PlannedTensor {
                                        data_offset: self.data_byte_count,
                                        byte_count,
                                        dtype: planned_tensor.dtype,
                                        written: false,
                                    },
                                );
                                self.data_byte_count = data_end;

                                Ok(self)
                            }
                        })
                    })
            })
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct PlannedShardBytes {
    data_section_offset: u64,
    shard_byte_count: u64,
}

#[derive(Debug)]
pub struct SafetensorsShardWriter {
    path: PathBuf,
    file: File,
    data_section_offset: u64,
    tensors: BTreeMap<String, PlannedTensor>,
}

impl SafetensorsShardWriter {
    /// # Errors
    ///
    /// Returns the [`SafetensorsShardWriterError`] of a shard file that exists already or cannot be created, of a tensor planned twice or whose bytes overflow 64-bit offsets, or of a header that cannot be written.
    pub fn create(
        path: &Path,
        planned_tensors: &[TensorSchemaEntry],
    ) -> Result<Self, SafetensorsShardWriterError> {
        File::create_new(path)
            .map_err(|source| SafetensorsShardWriterError::ShardNotCreated {
                path: path.to_path_buf(),
                source,
            })
            .and_then(|file| Self::new(path.to_path_buf(), file, planned_tensors))
    }

    fn new(
        path: PathBuf,
        file: File,
        planned_tensors: &[TensorSchemaEntry],
    ) -> Result<Self, SafetensorsShardWriterError> {
        planned_tensors
            .iter()
            .try_fold(
                PlannedShard {
                    entries: Map::new(),
                    tensors: BTreeMap::new(),
                    data_byte_count: 0,
                },
                PlannedShard::with_tensor,
            )
            .and_then(
                |PlannedShard {
                     entries,
                     tensors,
                     data_byte_count,
                 }| {
                    length_prefixed_safetensors_header(&Value::Object(entries)).and_then(|header| {
                        u64::try_from(header.len())
                            .map_err(SafetensorsShardWriterError::HeaderByteCountExceedsU64)
                            .and_then(|data_section_offset| {
                                data_section_offset
                                    .checked_add(data_byte_count)
                                    .ok_or(SafetensorsShardWriterError::ShardByteCountOverflow {
                                        data_byte_count,
                                        data_section_offset,
                                    })
                                    .map(|shard_byte_count| PlannedShardBytes {
                                        data_section_offset,
                                        shard_byte_count,
                                    })
                            })
                            .and_then(
                                |PlannedShardBytes {
                                     data_section_offset,
                                     shard_byte_count,
                                 }| {
                                    let writer = Self {
                                        path,
                                        file,
                                        data_section_offset,
                                        tensors,
                                    };

                                    writer
                                        .file
                                        .write_all_at(&header, 0)
                                        .map_err(Self::shard_write_error_mapper(&writer.path))
                                        .and_then(|()| {
                                            writer.file.set_len(shard_byte_count).map_err(
                                                Self::shard_write_error_mapper(&writer.path),
                                            )
                                        })
                                        .map(|()| writer)
                                },
                            )
                    })
                },
            )
    }

    /// # Errors
    ///
    /// Returns the [`SafetensorsShardWriterError`] of planned tensors left unwritten, or of a shard file that cannot be flushed to its storage.
    pub fn finish(self) -> Result<(), SafetensorsShardWriterError> {
        let unwritten_names: Vec<String> = self
            .tensors
            .iter()
            .filter(|(_, planned)| !planned.written)
            .map(|(name, _)| name.clone())
            .collect();

        if unwritten_names.is_empty() {
            self.file
                .sync_all()
                .map_err(Self::shard_write_error_mapper(&self.path))
        } else {
            Err(SafetensorsShardWriterError::TensorsNotWritten {
                path: self.path,
                unwritten_names,
            })
        }
    }

    /// # Errors
    ///
    /// Returns the [`SafetensorsShardWriterError`] of a tensor that is not planned, already written or of another byte count than planned, or of bytes that cannot be written.
    pub fn write_tensor(
        &mut self,
        name: &str,
        bytes: &[u8],
    ) -> Result<(), SafetensorsShardWriterError> {
        self.write_encoded(name, |_| Cow::Borrowed(bytes))
    }

    /// # Errors
    ///
    /// Returns the [`SafetensorsShardWriterError`] of a tensor that is not planned, already written or planned with another element count, or of bytes that cannot be written.
    pub fn write_values_from_f32(
        &mut self,
        name: &str,
        values: &[f32],
    ) -> Result<(), SafetensorsShardWriterError> {
        self.write_encoded(name, |dtype| Cow::Owned(dtype.encode_from_f32(values)))
    }

    fn shard_write_error_mapper(
        path: &Path,
    ) -> impl FnOnce(io::Error) -> SafetensorsShardWriterError + '_ {
        move |source| SafetensorsShardWriterError::ShardNotWritten {
            path: path.to_path_buf(),
            source,
        }
    }

    fn unwritten_planned_tensor<'tensors>(
        tensors: &'tensors mut BTreeMap<String, PlannedTensor>,
        name: &str,
    ) -> Result<&'tensors mut PlannedTensor, SafetensorsShardWriterError> {
        let planned =
            tensors
                .get_mut(name)
                .ok_or_else(|| SafetensorsShardWriterError::TensorNotPlanned {
                    name: name.to_owned(),
                })?;

        if planned.written {
            return Err(SafetensorsShardWriterError::TensorWrittenTwice {
                name: name.to_owned(),
            });
        }

        Ok(planned)
    }

    fn write_encoded<'bytes>(
        &mut self,
        name: &str,
        encoded: impl FnOnce(&'static dyn Dtype) -> Cow<'bytes, [u8]>,
    ) -> Result<(), SafetensorsShardWriterError> {
        let planned = Self::unwritten_planned_tensor(&mut self.tensors, name)?;
        let bytes = encoded(planned.dtype);

        Self::write_planned_tensor(
            &self.file,
            &self.path,
            self.data_section_offset,
            planned,
            name,
            &bytes,
        )
    }

    fn write_planned_tensor(
        file: &File,
        path: &Path,
        data_section_offset: u64,
        PlannedTensor {
            data_offset,
            byte_count,
            written,
            ..
        }: &mut PlannedTensor,
        name: &str,
        bytes: &[u8],
    ) -> Result<(), SafetensorsShardWriterError> {
        if u64::try_from(bytes.len()).ok() != Some(*byte_count) {
            return Err(
                SafetensorsShardWriterError::TensorByteCountDiffersFromPlan {
                    name: name.to_owned(),
                    planned_byte_count: *byte_count,
                    written_byte_count: bytes.len(),
                },
            );
        }

        file.write_all_at(bytes, data_section_offset.saturating_add(*data_offset))
            .map_err(Self::shard_write_error_mapper(path))
            .map(|()| {
                *written = true;
            })
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::fs::OpenOptions;
    use std::path::PathBuf;

    use tempfile::TempDir;

    use mist_dtype::dtype::Dtype;
    use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
    use mist_dtype_u8::u8_dtype::U8Dtype;
    use mist_safetensors_checkpoint::safetensors_shard_header::SafetensorsShardHeader;
    use mist_safetensors_checkpoint::safetensors_tensor_entry::SafetensorsTensorEntry;
    use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;

    use super::SafetensorsShardWriter;
    use crate::safetensors_shard_writer_error::SafetensorsShardWriterError;

    fn planned_tensors() -> Vec<TensorSchemaEntry> {
        vec![
            TensorSchemaEntry::new("weight".to_owned(), vec![2, 2], &Bf16Dtype),
            TensorSchemaEntry::new("codes".to_owned(), vec![3], &U8Dtype),
        ]
    }

    fn written_shard(directory: &TempDir) -> PathBuf {
        let path = directory.path().join("model.safetensors");
        let mut writer = SafetensorsShardWriter::create(&path, &planned_tensors()).unwrap();

        writer.write_tensor("codes", &[7, 8, 9]).unwrap();
        writer
            .write_tensor("weight", &[1, 2, 3, 4, 5, 6, 7, 8])
            .unwrap();
        writer.finish().unwrap();

        path
    }

    fn u8_tensor(name: &str, element_count: u64) -> TensorSchemaEntry {
        TensorSchemaEntry::new(name.to_owned(), vec![element_count], &U8Dtype)
    }

    #[test]
    fn created_shard_is_sized_for_every_planned_tensor_before_any_is_written() {
        let directory = TempDir::new().unwrap();
        let path = directory.path().join("model.safetensors");
        let _writer = SafetensorsShardWriter::create(&path, &planned_tensors()).unwrap();
        let header = SafetensorsShardHeader::read(&path).unwrap();

        assert_eq!(header.file_byte_length, header.data_section_offset + 8 + 3);
    }

    #[test]
    fn existing_shard_is_not_created_again() {
        let directory = TempDir::new().unwrap();
        let path = written_shard(&directory);

        assert!(matches!(
            SafetensorsShardWriter::create(&path, &planned_tensors()),
            Err(SafetensorsShardWriterError::ShardNotCreated { path: rejected, .. })
                if rejected == path
        ));
    }

    #[test]
    fn finishing_with_unwritten_tensors_is_rejected() {
        let directory = TempDir::new().unwrap();
        let mut writer = SafetensorsShardWriter::create(
            &directory.path().join("model.safetensors"),
            &planned_tensors(),
        )
        .unwrap();

        writer.write_tensor("codes", &[7, 8, 9]).unwrap();

        assert!(matches!(
            writer.finish(),
            Err(SafetensorsShardWriterError::TensorsNotWritten { unwritten_names, .. })
                if unwritten_names == ["weight"]
        ));
    }

    #[test]
    fn header_that_cannot_be_written_is_reported() {
        let full_device = OpenOptions::new().write(true).open("/dev/full").unwrap();

        assert!(matches!(
            SafetensorsShardWriter::new(
                PathBuf::from("/dev/full"),
                full_device,
                &planned_tensors()
            ),
            Err(SafetensorsShardWriterError::ShardNotWritten { .. })
        ));
    }

    #[test]
    fn shard_past_64_bit_offsets_is_rejected() {
        let directory = TempDir::new().unwrap();

        assert!(matches!(
            SafetensorsShardWriter::create(
                &directory.path().join("model.safetensors"),
                &[u8_tensor("huge", u64::MAX)],
            ),
            Err(SafetensorsShardWriterError::ShardByteCountOverflow {
                data_byte_count: u64::MAX,
                ..
            })
        ));
    }

    #[test]
    fn tensor_ending_past_64_bit_data_offsets_is_rejected() {
        let directory = TempDir::new().unwrap();

        assert!(matches!(
            SafetensorsShardWriter::create(
                &directory.path().join("model.safetensors"),
                &[u8_tensor("first", 1 << 63), u8_tensor("second", 1 << 63)],
            ),
            Err(SafetensorsShardWriterError::DataOffsetOverflow { name }) if name == "second"
        ));
    }

    #[test]
    fn tensor_of_another_byte_count_than_planned_is_rejected() {
        let directory = TempDir::new().unwrap();
        let mut writer = SafetensorsShardWriter::create(
            &directory.path().join("model.safetensors"),
            &planned_tensors(),
        )
        .unwrap();

        assert!(matches!(
            writer.write_tensor("codes", &[7, 8]),
            Err(
                SafetensorsShardWriterError::TensorByteCountDiffersFromPlan {
                    planned_byte_count: 3,
                    written_byte_count: 2,
                    ..
                }
            )
        ));
    }

    #[test]
    fn tensor_planned_twice_is_rejected() {
        let directory = TempDir::new().unwrap();

        assert!(matches!(
            SafetensorsShardWriter::create(
                &directory.path().join("model.safetensors"),
                &[u8_tensor("codes", 1), u8_tensor("codes", 1)],
            ),
            Err(SafetensorsShardWriterError::TensorPlannedTwice { name }) if name == "codes"
        ));
    }

    #[test]
    fn tensor_whose_byte_count_overflows_is_rejected() {
        let directory = TempDir::new().unwrap();

        assert!(matches!(
            SafetensorsShardWriter::create(
                &directory.path().join("model.safetensors"),
                &[TensorSchemaEntry::new(
                    "huge".to_owned(),
                    vec![u64::MAX, 2],
                    &U8Dtype
                )],
            ),
            Err(SafetensorsShardWriterError::TensorStorageBytesOverflow { name }) if name == "huge"
        ));
    }

    #[test]
    fn tensor_written_twice_is_rejected() {
        let directory = TempDir::new().unwrap();
        let mut writer = SafetensorsShardWriter::create(
            &directory.path().join("model.safetensors"),
            &planned_tensors(),
        )
        .unwrap();

        writer.write_tensor("codes", &[7, 8, 9]).unwrap();

        assert!(matches!(
            writer.write_tensor("codes", &[7, 8, 9]),
            Err(SafetensorsShardWriterError::TensorWrittenTwice { name }) if name == "codes"
        ));
    }

    #[test]
    fn unplanned_tensor_is_rejected() {
        let directory = TempDir::new().unwrap();
        let mut writer = SafetensorsShardWriter::create(
            &directory.path().join("model.safetensors"),
            &planned_tensors(),
        )
        .unwrap();

        assert!(matches!(
            writer.write_tensor("bias", &[1]),
            Err(SafetensorsShardWriterError::TensorNotPlanned { name }) if name == "bias"
        ));
    }

    #[test]
    fn values_from_f32_are_written_in_the_planned_dtype() {
        let directory = TempDir::new().unwrap();
        let path = directory.path().join("model.safetensors");
        let mut writer = SafetensorsShardWriter::create(&path, &planned_tensors()).unwrap();

        writer
            .write_values_from_f32("weight", &[1.0, -2.0, 0.5, 3.0])
            .unwrap();
        writer.write_tensor("codes", &[7, 8, 9]).unwrap();
        writer.finish().unwrap();

        let header = SafetensorsShardHeader::read(&path).unwrap();
        let bytes = fs::read(&path).unwrap();

        assert_eq!(
            bytes
                .get(usize::try_from(header.data_section_offset).unwrap()..)
                .unwrap()
                .get(..8)
                .unwrap(),
            Bf16Dtype.encode_from_f32(&[1.0, -2.0, 0.5, 3.0])
        );
    }

    #[test]
    fn written_tensors_are_read_back_at_their_planned_offsets() {
        let directory = TempDir::new().unwrap();
        let path = written_shard(&directory);
        let header = SafetensorsShardHeader::read(&path).unwrap();
        let bytes = fs::read(&path).unwrap();
        let data = bytes
            .get(usize::try_from(header.data_section_offset).unwrap()..)
            .unwrap();

        assert_eq!(
            (header.data_section_offset % 8, header.tensor_entries, data),
            (
                0,
                [
                    (
                        "codes".to_owned(),
                        SafetensorsTensorEntry {
                            dtype: "U8".to_owned(),
                            shape: vec![3],
                            data_offsets: [8, 11],
                        }
                    ),
                    (
                        "weight".to_owned(),
                        SafetensorsTensorEntry {
                            dtype: "BF16".to_owned(),
                            shape: vec![2, 2],
                            data_offsets: [0, 8],
                        }
                    )
                ]
                .into_iter()
                .collect(),
                &[1, 2, 3, 4, 5, 6, 7, 8, 7, 8, 9][..]
            )
        );
    }

    #[test]
    fn same_planned_tensors_write_identical_shards() {
        let first = TempDir::new().unwrap();
        let second = TempDir::new().unwrap();

        assert_eq!(
            fs::read(written_shard(&first)).unwrap(),
            fs::read(written_shard(&second)).unwrap()
        );
    }
}
