use mist_model_architecture_qwen3_5::qwen3_5_vision_encoder::Qwen3_5VisionEncoder;
use mist_model_variant_qwen3_5_0_8b::qwen3_5_0_8b::Qwen3_5_0_8b;

#[must_use]
pub const fn tiny_qwen3_5_vision_encoder() -> Qwen3_5VisionEncoder {
    Qwen3_5VisionEncoder {
        block_count: 1,
        hidden_size: 4,
        intermediate_size: 8,
        position_embedding_count: 4,
        patch_size: 2,
        ..Qwen3_5_0_8b::vision_encoder()
    }
}
