use serde_json::Value;

use mist_synthetic_safetensors_shard::safetensors_shard_contents::SafetensorsShardContents;
use mist_synthetic_safetensors_shard::synthetic_safetensors_shard_error::SyntheticSafetensorsShardError;

use crate::tiny_architecture_shard_contents::tiny_architecture_shard_contents;

/// # Errors
///
/// Returns the [`SyntheticSafetensorsShardError`] of contents that cannot be generated.
pub fn tiny_architecture_shard_contents_with_header_entry(
    name: &str,
    entry: Value,
) -> Result<SafetensorsShardContents, SyntheticSafetensorsShardError> {
    tiny_architecture_shard_contents().map(|mut contents| {
        contents.header.insert(name.to_owned(), entry);

        contents
    })
}
