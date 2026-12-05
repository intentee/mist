use serde_json::Value;

use mist_synthetic_safetensors_shard::safetensors_shard_contents::SafetensorsShardContents;

use crate::tiny_architecture_shard_contents::tiny_architecture_shard_contents;
use crate::written_shard_error::WrittenShardError;

/// # Errors
///
/// Returns the [`WrittenShardError`] of tiny contents that cannot be derived or generated.
pub fn tiny_architecture_shard_contents_with_header_entry(
    name: &str,
    entry: Value,
) -> Result<SafetensorsShardContents, WrittenShardError> {
    tiny_architecture_shard_contents().map(|mut contents| {
        contents.header.insert(name.to_owned(), entry);

        contents
    })
}
