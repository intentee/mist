use std::fs::File;
use std::path::PathBuf;

use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;

use crate::file_byte_range::FileByteRange;
use crate::safetensors_checkpoint_error::SafetensorsCheckpointError;
use crate::tensor_byte_range::TensorByteRange;

#[derive(Clone, Debug)]
pub struct LocatedTensor {
    pub schema_entry: TensorSchemaEntry,
    pub shard_path: PathBuf,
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
                File::open(&self.shard_path)
                    .and_then(|file| FileByteRange::read_consecutive(&file_byte_ranges, &file))
                    .map_err(|source| SafetensorsCheckpointError::TensorUnreadable {
                        name: self.schema_entry.name.clone(),
                        shard_path: self.shard_path.clone(),
                        source,
                    })
            })
    }

    /// # Errors
    ///
    /// Returns [`SafetensorsCheckpointError::TensorUnreadable`] when the shard no longer holds the tensor's bytes, or [`SafetensorsCheckpointError::TensorBytesNotDecodable`] when they are not values of the tensor's dtype.
    pub fn read_values(&self) -> Result<Vec<f64>, SafetensorsCheckpointError> {
        let dtype = self.schema_entry.dtype;
        let bytes_not_decodable = SafetensorsCheckpointError::TensorBytesNotDecodable {
            name: self.schema_entry.name.clone(),
            dtype: dtype.safetensors_dtype().tag(),
        };

        self.read_bytes()
            .and_then(|bytes| dtype.decode_to_f64(&bytes).ok_or(bytes_not_decodable))
    }
}
