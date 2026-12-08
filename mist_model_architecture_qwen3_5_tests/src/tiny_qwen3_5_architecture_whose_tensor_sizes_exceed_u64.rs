use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;

use crate::tiny_qwen3_5_architecture::tiny_qwen3_5_architecture;

#[must_use]
pub fn tiny_qwen3_5_architecture_whose_tensor_sizes_exceed_u64() -> Qwen3_5Architecture {
    Qwen3_5Architecture {
        hidden_size: u64::from(u32::MAX),
        embedding_rows: u64::from(u32::MAX),
        ..tiny_qwen3_5_architecture()
    }
}
