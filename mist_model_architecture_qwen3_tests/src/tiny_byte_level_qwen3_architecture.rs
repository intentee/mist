use mist_model_architecture_qwen3::qwen3_architecture::Qwen3Architecture;

use crate::tiny_qwen3_architecture::tiny_qwen3_architecture;

#[must_use]
pub fn tiny_byte_level_qwen3_architecture() -> Qwen3Architecture {
    Qwen3Architecture {
        embedding_rows: 272,
        layer_count: 1,
        ..tiny_qwen3_architecture()
    }
}
