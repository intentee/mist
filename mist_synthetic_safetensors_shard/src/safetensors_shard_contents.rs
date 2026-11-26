use serde_json::Map;
use serde_json::Value;

use crate::synthetic_safetensors_shard_error::SyntheticSafetensorsShardError;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SafetensorsShardContents {
    pub header: Map<String, Value>,
    pub data: Vec<u8>,
}

impl SafetensorsShardContents {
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
}
