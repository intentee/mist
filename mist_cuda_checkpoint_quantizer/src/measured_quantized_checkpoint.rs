use mist_checkpoint_file_paths::checkpoint_file_paths::CheckpointFilePaths;
use mist_quantization_fidelity::quantization_fidelity::QuantizationFidelity;

#[derive(Debug)]
pub struct MeasuredQuantizedCheckpoint {
    pub file_paths: CheckpointFilePaths,
    pub fidelity: QuantizationFidelity,
}
