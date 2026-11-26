use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_architecture_qwen3_5::qwen3_5_layer_layout::Qwen3_5LayerLayout;

use crate::tiny_qwen3_5_architecture::tiny_qwen3_5_architecture;

#[must_use]
pub fn tiny_byte_level_qwen3_5_architecture() -> Qwen3_5Architecture {
    let tiny_architecture = tiny_qwen3_5_architecture();

    Qwen3_5Architecture {
        embedding_rows: 272,
        layer_layout: Qwen3_5LayerLayout {
            layer_count: 1,
            ..tiny_architecture.layer_layout
        },
        ..tiny_architecture
    }
}
