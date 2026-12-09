use mist_quantization_fidelity::quantization_fidelity::QuantizationFidelity;
use mist_resolved_checkpoint_files::checkpoint_file_paths::CheckpointFilePaths;

#[derive(Debug)]
pub struct MeasuredQuantizedCheckpoint {
    pub file_paths: CheckpointFilePaths,
    pub fidelity: QuantizationFidelity,
}
