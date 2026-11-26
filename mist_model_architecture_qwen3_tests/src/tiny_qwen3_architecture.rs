use mist_model_architecture_qwen3::qwen3_architecture::Qwen3Architecture;
use mist_model_architecture_qwen3::qwen3_attention::Qwen3Attention;
use mist_model_variant_decision2_kai_0_6b::decision2_kai0_6b::Decision2Kai0_6b;

#[must_use]
pub fn tiny_qwen3_architecture() -> Qwen3Architecture {
    let published = Decision2Kai0_6b::default().architecture;

    Qwen3Architecture {
        hidden_size: 8,
        intermediate_size: 16,
        embedding_rows: 32,
        layer_count: 2,
        attention: Qwen3Attention {
            query_heads: 2,
            key_value_heads: 1,
            head_dimension: 4,
            ..published.attention
        },
        ..published
    }
}
