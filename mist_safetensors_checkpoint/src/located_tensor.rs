use std::fs::File;
use std::path::PathBuf;

use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;

use crate::file_byte_range::FileByteRange;
use crate::safetensors_checkpoint_error::SafetensorsCheckpointError;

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
        File::open(&self.shard_path)
            .and_then(|file| self.byte_range.read_bytes_from(&file))
            .map_err(|source| SafetensorsCheckpointError::TensorUnreadable {
                name: self.schema_entry.name.clone(),
                shard_path: self.shard_path.clone(),
                source,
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
