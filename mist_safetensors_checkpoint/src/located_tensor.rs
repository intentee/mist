use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::PathBuf;
use std::sync::Arc;

use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;

use crate::file_byte_range::FileByteRange;
use crate::safetensors_checkpoint_error::SafetensorsCheckpointError;
use crate::tensor_byte_range::TensorByteRange;

#[derive(Clone, Debug)]
pub struct LocatedTensor {
    pub schema_entry: TensorSchemaEntry,
    pub shard_path: PathBuf,
    pub(crate) shard_file: Arc<File>,
    pub byte_range: FileByteRange,
}

impl LocatedTensor {
    /// # Errors
    ///
    /// Returns [`SafetensorsCheckpointError::TensorUnreadable`] when the shard no longer holds the tensor's bytes.
    pub fn read_bytes(&self) -> Result<Vec<u8>, SafetensorsCheckpointError> {
        self.read_ranges(&[TensorByteRange {
            offset: 0,
            length: self.byte_range.length,
        }])
    }

    /// Reads the entire tensor directly into `destination` without allocating an intermediate buffer.
    ///
    /// # Errors
    ///
    /// Returns [`SafetensorsCheckpointError::TensorByteRangeOutsideTensor`] when `destination.len()` differs from the tensor's byte length, or [`SafetensorsCheckpointError::TensorUnreadable`] when reading fails.
    pub fn read_exact_into(
        &self,
        destination: &mut [u8],
    ) -> Result<(), SafetensorsCheckpointError> {
        let FileByteRange { offset, length } = self.byte_range;
        let requested_length = u64::try_from(destination.len()).unwrap_or(u64::MAX);

        (requested_length == length)
            .then_some(())
            .ok_or_else(
                || SafetensorsCheckpointError::TensorByteRangeOutsideTensor {
                    name: self.schema_entry.name.clone(),
                    offset: 0,
                    length: requested_length,
                    tensor_length: length,
                },
            )
            .and_then(|()| {
                self.shard_file
                    .read_exact_at(destination, offset)
                    .map_err(|source| SafetensorsCheckpointError::TensorUnreadable {
                        name: self.schema_entry.name.clone(),
                        shard_path: self.shard_path.clone(),
                        source,
                    })
            })
    }

    /// # Errors
    ///
    /// Returns [`SafetensorsCheckpointError::TensorByteRangeOutsideTensor`] for a byte range that does not lie within the tensor, or [`SafetensorsCheckpointError::TensorUnreadable`] when the shard no longer holds its bytes.
    pub fn read_ranges(
        &self,
        byte_ranges: &[TensorByteRange],
    ) -> Result<Vec<u8>, SafetensorsCheckpointError> {
        let FileByteRange {
            offset: tensor_offset,
            length: tensor_length,
        } = self.byte_range;

        byte_ranges
            .iter()
            .map(|&TensorByteRange { offset, length }| {
                let range_outside_tensor =
                    SafetensorsCheckpointError::TensorByteRangeOutsideTensor {
                        name: self.schema_entry.name.clone(),
                        offset,
                        length,
                        tensor_length,
                    };

                offset
                    .checked_add(length)
                    .filter(|&end| end <= tensor_length)
                    .and_then(|_end| tensor_offset.checked_add(offset))
                    .map(|file_offset| FileByteRange {
                        offset: file_offset,
                        length,
                    })
                    .ok_or(range_outside_tensor)
            })
            .collect::<Result<Vec<FileByteRange>, SafetensorsCheckpointError>>()
            .and_then(|file_byte_ranges| {
                FileByteRange::read_consecutive(&file_byte_ranges, &self.shard_file).map_err(
                    |source| SafetensorsCheckpointError::TensorUnreadable {
                        name: self.schema_entry.name.clone(),
                        shard_path: self.shard_path.clone(),
                        source,
                    },
                )
            })
    }
}
