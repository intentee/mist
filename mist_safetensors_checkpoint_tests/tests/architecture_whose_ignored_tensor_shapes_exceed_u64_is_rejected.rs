use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_architecture_qwen3_5::qwen3_5_checkpoint_layout::Qwen3_5CheckpointLayout;
use mist_model_architecture_qwen3_5::qwen3_5_vision_encoder::Qwen3_5VisionEncoder;
use mist_model_architecture_qwen3_5_tests::tiny_qwen3_5_architecture::tiny_qwen3_5_architecture;
use mist_model_architecture_qwen3_5_tests::tiny_qwen3_5_vision_encoder::tiny_qwen3_5_vision_encoder;
use mist_model_variant_qwen3_5_0_8b::qwen3_5_0_8b::Qwen3_5_0_8b;
use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_safetensors_checkpoint_tests::written_shard::WrittenShard;

#[test]
fn architecture_whose_ignored_tensor_shapes_exceed_u64_is_rejected() {
    let tiny = tiny_qwen3_5_architecture();
    let architecture = Qwen3_5Architecture {
        checkpoint_layout: Qwen3_5CheckpointLayout::ConditionalGeneration {
            vision_encoder: Qwen3_5VisionEncoder {
                hidden_size: u64::MAX,
                ..tiny_qwen3_5_vision_encoder()
            },
            multi_token_prediction: Qwen3_5_0_8b::multi_token_prediction(),
            ignored_tensor_dtype: tiny.checkpoint_weight_dtypes.projections,
        },
        ..tiny
    };
    let shard = WrittenShard::write_tiny_qwen3_5_synthetic_shard().unwrap();

    assert!(matches!(
        ValidatedSafetensorsCheckpoint::read_headers_and_validate(&architecture, &[shard.path]),
        Err(SafetensorsCheckpointError::IgnoredTensorSchemaArithmeticOverflow)
    ));
}
