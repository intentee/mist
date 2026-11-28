use serde_json::Map;
use serde_json::Value;

use mist_safetensors_checkpoint::safetensors_tensor_entry::SafetensorsTensorEntry;

use crate::synthetic_safetensors_shard_error::SyntheticSafetensorsShardError;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SafetensorsShardContents {
    pub header: Map<String, Value>,
    pub data: Vec<u8>,
}

impl SafetensorsShardContents {
    /// # Errors
    ///
    /// Returns the [`SyntheticSafetensorsShardError`] of a tensor the header does not hold or cannot parse, or of a row outside the tensor's data.
    pub fn with_row_replaced(
        mut self,
        tensor_name: &str,
        row_index: usize,
        row_bytes: &[u8],
    ) -> Result<Self, SyntheticSafetensorsShardError> {
        let SafetensorsTensorEntry {
            data_offsets: [tensor_begin, tensor_end],
            ..
        } = self.tensor_entry(tensor_name)?;
        let row_outside = || SyntheticSafetensorsShardError::RowOutsideTensorData {
            name: tensor_name.to_owned(),
            row_index,
        };
        let tensor_begin = usize::try_from(tensor_begin)
            .map_err(SyntheticSafetensorsShardError::TensorDataOffsetExceedsUsize)?;
        let tensor_end = usize::try_from(tensor_end)
            .map_err(SyntheticSafetensorsShardError::TensorDataOffsetExceedsUsize)?;
        let row_begin = row_index
            .checked_mul(row_bytes.len())
            .and_then(|row_offset| tensor_begin.checked_add(row_offset))
            .ok_or_else(row_outside)?;
        let row_end = row_begin
            .checked_add(row_bytes.len())
            .filter(|&row_end| row_end <= tensor_end)
            .ok_or_else(row_outside)?;

        self.data
            .get_mut(row_begin..row_end)
            .ok_or_else(row_outside)?
            .copy_from_slice(row_bytes);

        Ok(self)
    }

    /// # Errors
    ///
    /// Returns [`SyntheticSafetensorsShardError::ByteCountExceedsU64`] when the header length does not fit in 64 bits.
    pub fn encode(&self) -> Result<Vec<u8>, SyntheticSafetensorsShardError> {
        Self::encode_header_and_data(&Value::Object(self.header.clone()), &self.data)
    }

    /// # Errors
    ///
    /// Returns [`SyntheticSafetensorsShardError::ByteCountExceedsU64`] when the header length does not fit in 64 bits.
    pub fn encode_header_and_data(
        header: &Value,
        data: &[u8],
    ) -> Result<Vec<u8>, SyntheticSafetensorsShardError> {
        let header = header.to_string().into_bytes();

        u64::try_from(header.len())
            .map_err(SyntheticSafetensorsShardError::ByteCountExceedsU64)
            .map(|header_length| {
                header_length
                    .to_le_bytes()
                    .into_iter()
                    .chain(header)
                    .chain(data.iter().copied())
                    .collect()
            })
    }

    /// # Errors
    ///
    /// Returns the [`SyntheticSafetensorsShardError`] of a tensor the header does not hold or cannot parse, or of data offsets outside the shard.
    pub fn tensor_bytes(&self, tensor_name: &str) -> Result<&[u8], SyntheticSafetensorsShardError> {
        let SafetensorsTensorEntry {
            data_offsets: [tensor_begin, tensor_end],
            ..
        } = self.tensor_entry(tensor_name)?;
        let tensor_begin = usize::try_from(tensor_begin)
            .map_err(SyntheticSafetensorsShardError::TensorDataOffsetExceedsUsize)?;
        let tensor_end = usize::try_from(tensor_end)
            .map_err(SyntheticSafetensorsShardError::TensorDataOffsetExceedsUsize)?;

        self.data.get(tensor_begin..tensor_end).ok_or_else(|| {
            SyntheticSafetensorsShardError::TensorDataOutsideShard {
                name: tensor_name.to_owned(),
            }
        })
    }

    fn tensor_entry(
        &self,
        tensor_name: &str,
    ) -> Result<SafetensorsTensorEntry, SyntheticSafetensorsShardError> {
        self.header
            .get(tensor_name)
            .cloned()
            .ok_or_else(|| SyntheticSafetensorsShardError::TensorEntryMissing {
                name: tensor_name.to_owned(),
            })
            .and_then(|entry| {
                serde_json::from_value(entry)
                    .map_err(SyntheticSafetensorsShardError::TensorEntryUnparsable)
            })
    }
}
