use std::path::PathBuf;

use mist_huggingface_cache_lookup::huggingface_cache_lookup::HuggingFaceCacheLookup;
use mist_huggingface_cache_lookup::huggingface_cache_lookup_error::HuggingFaceCacheLookupError;
use mist_huggingface_checkpoint_pin::checkpoint_file_role::CheckpointFileRole;
use mist_huggingface_hub_client::local_checkpoint_file::LocalCheckpointFile;
use mist_huggingface_hub_client::local_checkpoint_files::LocalCheckpointFiles;
use mist_model_variant::model_variant::ModelVariant;

use crate::checkpoint_file_path::CheckpointFilePath;
use crate::cuda_model_server_error::CudaModelServerError;
use crate::engine_checkpoint_files::EngineCheckpointFiles;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CheckpointFilePaths {
    pub files: Vec<CheckpointFilePath>,
}

impl CheckpointFilePaths {
    /// # Errors
    ///
    /// Returns [`CudaModelServerError::CheckpointNotCached`] when a pinned file of the variant is not in the shared Hugging Face cache.
    pub fn find_cached(variant: &dyn ModelVariant) -> Result<Self, CudaModelServerError> {
        variant
            .checkpoint_pins()
            .iter()
            .map(|checkpoint_pin| {
                HuggingFaceCacheLookup::default().find_cached_checkpoint_files(checkpoint_pin)
            })
            .collect::<Result<Vec<LocalCheckpointFiles>, HuggingFaceCacheLookupError>>()
            .map_err(CudaModelServerError::CheckpointNotCached)
            .map(|local_checkpoint_files| Self {
                files: local_checkpoint_files
                    .into_iter()
                    .flat_map(|LocalCheckpointFiles { files }| files)
                    .map(
                        |LocalCheckpointFile {
                             checkpoint_file,
                             local_path,
                         }| CheckpointFilePath {
                            role: checkpoint_file.role,
                            path: local_path,
                        },
                    )
                    .collect(),
            })
    }

    /// # Errors
    ///
    /// Returns [`CudaModelServerError::CheckpointRoleNotExactlyOneFile`] when the files hold no tokenizer or more than one.
    pub fn engine_checkpoint_files(&self) -> Result<EngineCheckpointFiles, CudaModelServerError> {
        self.single_path_for_role(CheckpointFileRole::Tokenizer)
            .map(|tokenizer_path| EngineCheckpointFiles {
                weight_shard_paths: self.paths_for_role(CheckpointFileRole::WeightsShard),
                tokenizer_path,
            })
    }

    #[must_use]
    pub fn paths_for_role(&self, role: CheckpointFileRole) -> Vec<PathBuf> {
        self.files
            .iter()
            .filter(
                |&&CheckpointFilePath {
                     role: file_role, ..
                 }| file_role == role,
            )
            .map(|CheckpointFilePath { path, .. }| path.clone())
            .collect()
    }

    /// # Errors
    ///
    /// Returns [`CudaModelServerError::CheckpointRoleNotExactlyOneFile`] when the files hold no file of the role or more than one.
    pub fn single_path_for_role(
        &self,
        role: CheckpointFileRole,
    ) -> Result<PathBuf, CudaModelServerError> {
        let paths = self.paths_for_role(role);
        let not_exactly_one_file = CudaModelServerError::CheckpointRoleNotExactlyOneFile {
            role,
            file_count: paths.len(),
        };

        <[PathBuf; 1]>::try_from(paths)
            .ok()
            .ok_or(not_exactly_one_file)
            .map(|[path]| path)
    }
}
