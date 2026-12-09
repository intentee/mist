use std::path::Path;
use std::path::PathBuf;

#[must_use]
pub fn tiny_byte_level_tokenizer_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("fixtures")
        .join("tiny_byte_level_tokenizer.json")
}
