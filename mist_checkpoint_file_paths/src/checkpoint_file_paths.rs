use std::path::PathBuf;

use mist_huggingface_cache_lookup::huggingface_cache_lookup::HuggingFaceCacheLookup;
use mist_huggingface_cache_lookup::huggingface_cache_lookup_error::HuggingFaceCacheLookupError;
use mist_huggingface_checkpoint_pin::checkpoint_file_role::CheckpointFileRole;
use mist_huggingface_checkpoint_pin::huggingface_checkpoint_pin::HuggingFaceCheckpointPin;
use mist_huggingface_hub_client::local_checkpoint_file::LocalCheckpointFile;
use mist_huggingface_hub_client::local_checkpoint_files::LocalCheckpointFiles;

use crate::checkpoint_file_path::CheckpointFilePath;
use crate::checkpoint_file_paths_error::CheckpointFilePathsError;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CheckpointFilePaths {
    pub files: Vec<CheckpointFilePath>,
}

impl From<Vec<LocalCheckpointFiles>> for CheckpointFilePaths {
    fn from(local_checkpoint_files: Vec<LocalCheckpointFiles>) -> Self {
        Self {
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
        }
    }
}

impl CheckpointFilePaths {
    /// # Errors
    ///
    /// Returns [`CheckpointFilePathsError::CheckpointNotCached`] when a file of the pins is not in the shared Hugging Face cache.
    pub fn find_cached(
        checkpoint_pins: &[HuggingFaceCheckpointPin],
    ) -> Result<Self, CheckpointFilePathsError> {
        checkpoint_pins
            .iter()
            .map(|checkpoint_pin| {
                HuggingFaceCacheLookup::default().find_cached_checkpoint_files(checkpoint_pin)
            })
            .collect::<Result<Vec<LocalCheckpointFiles>, HuggingFaceCacheLookupError>>()
            .map(Self::from)
            .map_err(CheckpointFilePathsError::CheckpointNotCached)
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
    /// Returns [`CheckpointFilePathsError::RoleNotExactlyOneFile`] when the files hold no file of the role or more than one.
    pub fn single_path_for_role(
        &self,
        role: CheckpointFileRole,
    ) -> Result<PathBuf, CheckpointFilePathsError> {
        let paths = self.paths_for_role(role);
        let not_exactly_one_file = CheckpointFilePathsError::RoleNotExactlyOneFile {
            role,
            file_count: paths.len(),
        };

        <[PathBuf; 1]>::try_from(paths)
            .ok()
            .ok_or(not_exactly_one_file)
            .map(|[path]| path)
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use mist_huggingface_checkpoint_pin::checkpoint_file_role::CheckpointFileRole;
    use mist_huggingface_download::huggingface_downloader::HuggingFaceDownloader;
    use mist_model_variant_qwen3_5_0_8b_tests::qwen3_5_0_8b_pin_restricted_to_file::qwen3_5_0_8b_pin_restricted_to_file;

    use super::CheckpointFilePaths;
    use crate::checkpoint_file_path::CheckpointFilePath;
    use crate::checkpoint_file_paths_error::CheckpointFilePathsError;

    fn shard_paths() -> CheckpointFilePaths {
        CheckpointFilePaths {
            files: ["first.safetensors", "second.safetensors"]
                .map(|path| CheckpointFilePath {
                    role: CheckpointFileRole::WeightsShard,
                    path: PathBuf::from(path),
                })
                .to_vec(),
        }
    }

    #[test]
    fn cached_pins_resolve_to_the_downloaded_files() {
        let license = qwen3_5_0_8b_pin_restricted_to_file("LICENSE");
        let downloaded = HuggingFaceDownloader::default()
            .download_into_cache(&license)
            .unwrap();

        assert_eq!(
            CheckpointFilePaths::find_cached(&[license]).unwrap(),
            CheckpointFilePaths::from(vec![downloaded])
        );
    }

    #[test]
    fn uncached_pin_is_not_found() {
        assert!(matches!(
            CheckpointFilePaths::find_cached(&[qwen3_5_0_8b_pin_restricted_to_file(
                "file-never-requested-from-the-hub"
            )]),
            Err(CheckpointFilePathsError::CheckpointNotCached(_))
        ));
    }

    #[test]
    fn role_held_by_one_file_resolves_to_its_path() {
        assert_eq!(
            CheckpointFilePaths {
                files: vec![CheckpointFilePath {
                    role: CheckpointFileRole::Tokenizer,
                    path: PathBuf::from("tokenizer.json"),
                }],
            }
            .single_path_for_role(CheckpointFileRole::Tokenizer)
            .unwrap(),
            PathBuf::from("tokenizer.json")
        );
    }

    #[test]
    fn role_held_by_two_files_has_no_single_path() {
        assert!(matches!(
            shard_paths().single_path_for_role(CheckpointFileRole::WeightsShard),
            Err(CheckpointFilePathsError::RoleNotExactlyOneFile {
                role: CheckpointFileRole::WeightsShard,
                file_count: 2,
            })
        ));
    }

    #[test]
    fn paths_for_role_keep_the_order_of_the_files() {
        assert_eq!(
            shard_paths().paths_for_role(CheckpointFileRole::WeightsShard),
            [
                PathBuf::from("first.safetensors"),
                PathBuf::from("second.safetensors")
            ]
        );
    }
}
