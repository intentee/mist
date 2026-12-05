use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_architecture_qwen3_5::qwen3_5_checkpoint_layout::Qwen3_5CheckpointLayout;
use mist_model_architecture_qwen3_5::qwen3_5_multi_token_prediction::Qwen3_5MultiTokenPrediction;
use mist_model_architecture_qwen3_5::qwen3_5_vision_encoder::Qwen3_5VisionEncoder;
use mist_model_architecture_qwen3_5_tests::tiny_qwen3_5_architecture::tiny_qwen3_5_architecture;
use mist_model_architecture_qwen3_5_tests::tiny_qwen3_5_vision_encoder::tiny_qwen3_5_vision_encoder;

#[test]
fn vision_encoder_widths_whose_products_overflow_u64_have_no_decoder_layout_and_tensor_schemas() {
    let tiny = tiny_qwen3_5_architecture();
    let architecture = Qwen3_5Architecture {
        checkpoint_layout: Qwen3_5CheckpointLayout::ConditionalGeneration {
            vision_encoder: Qwen3_5VisionEncoder {
                hidden_size: u64::MAX,
                ..tiny_qwen3_5_vision_encoder()
            },
            multi_token_prediction: Qwen3_5MultiTokenPrediction { layer_count: 1 },
            ignored_tensor_dtype: tiny.checkpoint_weight_dtypes.projections,
        },
        ..tiny
    };

    assert!(
        architecture
            .checked_decoder_layout_and_tensor_schemas()
            .is_none()
    );
}
