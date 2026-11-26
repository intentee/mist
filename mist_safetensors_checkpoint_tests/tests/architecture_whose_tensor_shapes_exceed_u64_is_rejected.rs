use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_architecture_qwen3_5::qwen3_5_full_attention::Qwen3_5FullAttention;
use mist_model_architecture_qwen3_5_tests::tiny_qwen3_5_architecture::tiny_qwen3_5_architecture;
use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;

#[test]
fn architecture_whose_tensor_shapes_exceed_u64_is_rejected() {
    let tiny = tiny_qwen3_5_architecture();
    let architecture = Qwen3_5Architecture {
        full_attention: Qwen3_5FullAttention {
            query_heads: u64::MAX,
            ..tiny.full_attention
        },
        ..tiny
    };

    assert!(matches!(
        ValidatedSafetensorsCheckpoint::read_headers_and_validate(&architecture, &[]),
        Err(SafetensorsCheckpointError::ConsumedTensorSchemaArithmeticOverflow)
    ));
}
