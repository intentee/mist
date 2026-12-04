use std::collections::BTreeMap;
use std::fs::File;
use std::io;
use std::path::Path;
use std::path::PathBuf;

use serde::Deserialize;
use serde_json::Value;

use crate::file_byte_range::FileByteRange;
use crate::safetensors_checkpoint_error::SafetensorsCheckpointError;
use crate::safetensors_tensor_entry::SafetensorsTensorEntry;

#[derive(Deserialize)]
struct SafetensorsHeaderDocument {
    #[serde(rename = "__metadata__")]
    metadata: Option<BTreeMap<String, String>>,
    #[serde(flatten)]
    tensor_entries: BTreeMap<String, Value>,
}

struct OpenedShardFile {
    file: File,
    header_length: u64,
    file_byte_length: u64,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SafetensorsShardHeader {
    pub shard_path: PathBuf,
    pub file_byte_length: u64,
    pub data_section_offset: u64,
    pub metadata: Option<BTreeMap<String, String>>,
    pub tensor_entries: BTreeMap<String, SafetensorsTensorEntry>,
}

impl SafetensorsShardHeader {
    /// # Errors
    ///
    /// Returns a [`SafetensorsCheckpointError`] when the shard cannot be read or its header is not a safetensors header.
    pub fn read(shard_path: &Path) -> Result<Self, SafetensorsCheckpointError> {
        let unreadable = |source| SafetensorsCheckpointError::ShardUnreadable {
            shard_path: shard_path.to_path_buf(),
            source,
        };
        let length_prefix_bytes = Self::length_prefix_bytes();
        let OpenedShardFile {
            file,
            header_length,
            file_byte_length,
        } = File::open(shard_path)
            .and_then(|file| {
                FileByteRange {
                    offset: 0,
                    length: length_prefix_bytes,
                }
                .read_bytes_from(&file)
                .and_then(|prefix| {
                    prefix
                        .as_slice()
                        .try_into()
                        .map(u64::from_le_bytes)
                        .map_err(io::Error::other)
                })
                .and_then(|header_length| {
                    file.metadata().map(|metadata| OpenedShardFile {
                        header_length,
                        file_byte_length: metadata.len(),
                        file,
                    })
                })
            })
            .map_err(unreadable)?;

        let maximum_header_bytes = Self::maximum_header_bytes();

        if header_length > maximum_header_bytes {
            return Err(SafetensorsCheckpointError::HeaderTooLarge {
                shard_path: shard_path.to_path_buf(),
                declared_header_bytes: header_length,
                maximum_header_bytes,
            });
        }

        let header = FileByteRange {
            offset: length_prefix_bytes,
            length: header_length,
        }
        .read_bytes_from(&file)
        .map_err(unreadable)?;
        let SafetensorsHeaderDocument {
            metadata,
            tensor_entries,
        } = serde_json::from_slice::<SafetensorsHeaderDocument>(&header).map_err(|source| {
            SafetensorsCheckpointError::HeaderUnparsable {
                shard_path: shard_path.to_path_buf(),
                source,
            }
        })?;
        let tensor_entries = tensor_entries
            .into_iter()
            .map(|(name, entry)| {
                serde_json::from_value::<SafetensorsTensorEntry>(entry)
                    .map(|tensor_entry| (name.clone(), tensor_entry))
                    .map_err(|source| SafetensorsCheckpointError::TensorEntryUnparsable {
                        name,
                        shard_path: shard_path.to_path_buf(),
                        source,
                    })
            })
            .collect::<Result<BTreeMap<String, SafetensorsTensorEntry>, SafetensorsCheckpointError>>()?;

        Ok(Self {
            shard_path: shard_path.to_path_buf(),
            file_byte_length,
            data_section_offset: length_prefix_bytes.saturating_add(header_length),
            metadata,
            tensor_entries,
        })
    }

    fn length_prefix_bytes() -> u64 {
        u64::from(u64::BITS / u8::BITS)
    }

    const fn maximum_header_bytes() -> u64 {
        100_000_000
    }
}
