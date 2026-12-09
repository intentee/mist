use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use tempfile::TempDir;

use mist_cuda_checkpoint_quantizer::cuda_checkpoint_quantizer::CudaCheckpointQuantizer;
use mist_cuda_checkpoint_quantizer::measured_quantized_checkpoint::MeasuredQuantizedCheckpoint;
use mist_cuda_checkpoint_quantizer::quantizable_model::QuantizableModel;
use mist_resolved_checkpoint_files::checkpoint_file_paths::CheckpointFilePaths;
use mist_supported_models::supported_model::SupportedModel;
use mist_tokenizer::model_tokenizer::ModelTokenizer;

use crate::model_trials_error::ModelTrialsError;

pub struct QuantizedTrialCheckpoint {
    pub directory: TempDir,
    pub checkpoint: MeasuredQuantizedCheckpoint,
}

impl QuantizedTrialCheckpoint {
    pub fn written(
        supported_model: &SupportedModel,
        source_files: &CheckpointFilePaths,
        tokenizer: &ModelTokenizer,
        temporary_directory: &Path,
    ) -> Result<Self, ModelTrialsError> {
        let served_model_id = supported_model.variant().served_model_id();
        let started = Instant::now();
        let directory = TempDir::new_in(temporary_directory).map_err(|source| {
            ModelTrialsError::QuantizationDirectoryNotCreated {
                served_model_id,
                source,
            }
        })?;
        let checkpoint = QuantizableModel::of(supported_model)
            .and_then(|model| {
                CudaCheckpointQuantizer {
                    model: &model,
                    source_files,
                    tokenizer,
                    interrupted: &AtomicBool::new(false),
                }
                .quantize(&directory.path().join(served_model_id))
            })
            .map_err(|source| ModelTrialsError::CheckpointQuantizationFailed {
                served_model_id,
                source: Box::new(source),
            })?;

        println!("{served_model_id}: quantized in {:.2?}", started.elapsed());

        Ok(Self {
            directory,
            checkpoint,
        })
    }

    pub fn removed(self, served_model_id: &'static str) -> Result<(), ModelTrialsError> {
        self.directory
            .close()
            .map_err(|source| ModelTrialsError::QuantizationDirectoryNotRemoved {
                served_model_id,
                source,
            })
    }
}
