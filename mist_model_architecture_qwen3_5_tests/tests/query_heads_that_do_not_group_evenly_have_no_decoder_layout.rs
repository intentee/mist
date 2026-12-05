use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_architecture_qwen3_5::qwen3_5_full_attention::Qwen3_5FullAttention;
use mist_model_architecture_qwen3_5_tests::tiny_qwen3_5_architecture::tiny_qwen3_5_architecture;

#[test]
fn query_heads_that_do_not_group_evenly_have_no_decoder_layout() {
    let architecture = tiny_qwen3_5_architecture();

    assert!(
        Qwen3_5Architecture {
            full_attention: Qwen3_5FullAttention {
                query_heads: 3,
                key_value_heads: 2,
                ..architecture.full_attention
            },
            ..architecture
        }
        .checked_decoder_layout_and_tensor_schemas()
        .is_none()
    );
}
