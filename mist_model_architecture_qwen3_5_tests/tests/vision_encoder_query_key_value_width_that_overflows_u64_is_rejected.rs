use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_architecture_qwen3_5::qwen3_5_architecture_error::Qwen3_5ArchitectureError;
use mist_model_architecture_qwen3_5::qwen3_5_checkpoint_layout::Qwen3_5CheckpointLayout;
use mist_model_architecture_qwen3_5::qwen3_5_multi_token_prediction::Qwen3_5MultiTokenPrediction;
use mist_model_architecture_qwen3_5::qwen3_5_quantity::Qwen3_5Quantity;
use mist_model_architecture_qwen3_5::qwen3_5_vision_encoder::Qwen3_5VisionEncoder;
use mist_model_architecture_qwen3_5_tests::tiny_qwen3_5_architecture::tiny_qwen3_5_architecture;
use mist_model_architecture_qwen3_5_tests::tiny_qwen3_5_vision_encoder::tiny_qwen3_5_vision_encoder;

#[test]
fn vision_encoder_query_key_value_width_that_overflows_u64_is_rejected() {
    let tiny = tiny_qwen3_5_architecture();

    assert!(matches!(
        Qwen3_5Architecture {
            checkpoint_layout: Qwen3_5CheckpointLayout::ConditionalGeneration {
                vision_encoder: Qwen3_5VisionEncoder {
                    hidden_size: u64::MAX,
                    ..tiny_qwen3_5_vision_encoder()
                },
                multi_token_prediction: Qwen3_5MultiTokenPrediction { layer_count: 1 },
                ignored_tensor_dtype: tiny.checkpoint_weight_dtypes.projections,
            },
            ..tiny
        }
        .decoder_layout_and_tensor_schemas(),
        Err(Qwen3_5ArchitectureError::QuantityPastU64 {
            quantity: Qwen3_5Quantity::VisionQueryKeyValueWidth
        })
    ));
}
