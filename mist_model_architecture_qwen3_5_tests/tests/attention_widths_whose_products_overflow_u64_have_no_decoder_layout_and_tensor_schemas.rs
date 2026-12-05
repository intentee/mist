use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_architecture_qwen3_5::qwen3_5_full_attention::Qwen3_5FullAttention;
use mist_model_architecture_qwen3_5_tests::tiny_qwen3_5_architecture::tiny_qwen3_5_architecture;

#[test]
fn attention_widths_whose_products_overflow_u64_have_no_decoder_layout_and_tensor_schemas() {
    let tiny = tiny_qwen3_5_architecture();
    let architecture = Qwen3_5Architecture {
        full_attention: Qwen3_5FullAttention {
            query_heads: u64::MAX,
            ..tiny.full_attention
        },
        ..tiny
    };

    assert!(
        architecture
            .checked_decoder_layout_and_tensor_schemas()
            .is_none()
    );
}
