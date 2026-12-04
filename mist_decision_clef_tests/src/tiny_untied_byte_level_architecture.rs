use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_architecture_qwen3_5::qwen3_5_lm_head::Qwen3_5LmHead;
use mist_model_architecture_qwen3_5_tests::tiny_byte_level_qwen3_5_architecture::tiny_byte_level_qwen3_5_architecture;

#[must_use]
pub fn tiny_untied_byte_level_architecture() -> Qwen3_5Architecture {
    Qwen3_5Architecture {
        lm_head: Qwen3_5LmHead::Untied,
        ..tiny_byte_level_qwen3_5_architecture()
    }
}
