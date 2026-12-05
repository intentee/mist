use serde_json::Value;

use crate::safetensors_shard_writer_error::SafetensorsShardWriterError;

/// The multiple a header's length is padded to with spaces: 8 bytes, as safetensors' own writer forces it (`huggingface/safetensors@v0.7.0`, `safetensors/src/tensor.rs:256-258`), within the trailing whitespace padding its format allows (`README.md`, "Format").
const HEADER_ALIGNMENT_BYTES: usize = 8;

/// # Errors
///
/// Returns [`SafetensorsShardWriterError::HeaderByteCountExceedsU64`] when the padded header length does not fit in 64 bits.
pub fn length_prefixed_safetensors_header(
    header: &Value,
) -> Result<Vec<u8>, SafetensorsShardWriterError> {
    let mut header_bytes = header.to_string().into_bytes();
    let padded_byte_count = header_bytes.len().next_multiple_of(HEADER_ALIGNMENT_BYTES);

    header_bytes.resize(padded_byte_count, b' ');

    u64::try_from(header_bytes.len())
        .map_err(SafetensorsShardWriterError::HeaderByteCountExceedsU64)
        .map(|header_byte_count| {
            header_byte_count
                .to_le_bytes()
                .into_iter()
                .chain(header_bytes)
                .collect()
        })
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::length_prefixed_safetensors_header;

    #[test]
    fn header_is_length_prefixed_and_padded_with_spaces_to_eight_bytes() {
        assert_eq!(
            length_prefixed_safetensors_header(&json!({"a": 1})).unwrap(),
            [&8_u64.to_le_bytes()[..], b"{\"a\":1}"]
                .concat()
                .into_iter()
                .chain(*b" ")
                .collect::<Vec<u8>>()
        );
    }
}
