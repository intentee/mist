use mist_backend_cuda_tests::tiny_calibration_qwen3_5_architecture::tiny_calibration_qwen3_5_architecture;
use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_architecture_qwen3_5::qwen3_5_checkpoint_layout::Qwen3_5CheckpointLayout;

#[must_use]
pub fn tiny_quantization_source_architecture() -> Qwen3_5Architecture {
    Qwen3_5Architecture {
        checkpoint_layout: Qwen3_5CheckpointLayout::TextModel,
        ..tiny_calibration_qwen3_5_architecture()
    }
}
