use std::path::PathBuf;

use mist_checkpoint_file_paths::checkpoint_file_paths::CheckpointFilePaths;
use mist_huggingface_checkpoint_pin::checkpoint_file_role::CheckpointFileRole;

use crate::cuda_model_server_error::CudaModelServerError;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EngineCheckpointFiles {
    pub weight_shard_paths: Vec<PathBuf>,
    pub tokenizer_path: PathBuf,
}

impl EngineCheckpointFiles {
    /// # Errors
    ///
    /// Returns [`CudaModelServerError::CheckpointRoleNotExactlyOneFile`] when the files hold no tokenizer or more than one.
    pub fn of_checkpoint_file_paths(
        checkpoint_file_paths: &CheckpointFilePaths,
    ) -> Result<Self, CudaModelServerError> {
        checkpoint_file_paths
            .single_path_for_role(CheckpointFileRole::Tokenizer)
            .map_err(CudaModelServerError::CheckpointRoleNotExactlyOneFile)
            .map(|tokenizer_path| Self {
                weight_shard_paths: checkpoint_file_paths
                    .paths_for_role(CheckpointFileRole::WeightsShard),
                tokenizer_path,
            })
    }
}
