use std::collections::BTreeSet;
use std::fs;
use std::path::Path;
use std::path::PathBuf;

use mist_huggingface_cache_lookup::huggingface_cache_lookup::HuggingFaceCacheLookup;
use mist_huggingface_cache_lookup::huggingface_cache_lookup_error::HuggingFaceCacheLookupError;
use mist_huggingface_checkpoint_pin::checkpoint_file::CheckpointFile;
use mist_huggingface_checkpoint_pin::checkpoint_file_role::CheckpointFileRole;
use mist_huggingface_checkpoint_pin::huggingface_repository_pin::HuggingFaceRepositoryPin;
use mist_huggingface_hub_client::local_checkpoint_file::LocalCheckpointFile;
use mist_huggingface_hub_client::local_checkpoint_files::LocalCheckpointFiles;
use mist_model_checkpoint::model_checkpoint::ModelCheckpoint;

use crate::checkpoint_file_path::CheckpointFilePath;
use crate::checkpoint_file_paths_error::CheckpointFilePathsError;
use crate::checkpoint_location::CheckpointLocation;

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
    /// Returns [`CheckpointFilePathsError::CheckpointNotReadFromHuggingFaceCache`] when a pinned file cannot be read from the Hugging Face cache: it is not cached, or the Hugging Face client cannot be initialized or cannot retrieve it.
    pub fn cached(
        repository_pins: &[HuggingFaceRepositoryPin],
    ) -> Result<Self, CheckpointFilePathsError> {
        HuggingFaceCacheLookup::new()
            .and_then(|cache_lookup| {
                repository_pins
                    .iter()
                    .map(|repository_pin| cache_lookup.find_cached_checkpoint_files(repository_pin))
                    .collect::<Result<Vec<LocalCheckpointFiles>, HuggingFaceCacheLookupError>>()
            })
            .map(Self::from)
            .map_err(CheckpointFilePathsError::CheckpointNotReadFromHuggingFaceCache)
    }

    /// # Errors
    ///
    /// Returns the [`CheckpointFilePathsError`] of a pinned file that cannot be read from the Hugging Face cache, of a quantized checkpoint paired with the Hugging Face cache location, or, in a directory, of a declared path that two files share, that cannot be read or that is not a file.
    pub fn locate(
        checkpoint: &ModelCheckpoint<'_>,
        checkpoint_location: &CheckpointLocation,
    ) -> Result<Self, CheckpointFilePathsError> {
        match (checkpoint_location, checkpoint) {
            (CheckpointLocation::Directory(directory), _) => {
                Self::find_in_directory(&checkpoint.files(), directory)
            }
            (CheckpointLocation::HuggingFaceCache, ModelCheckpoint::Published(pins)) => {
                Self::cached(pins)
            }
            (CheckpointLocation::HuggingFaceCache, ModelCheckpoint::Quantized(_)) => {
                Err(CheckpointFilePathsError::QuantizedCheckpointGivenHuggingFaceCacheLocation)
            }
        }
    }

    fn find_in_directory(
        files: &[CheckpointFile],
        directory: &Path,
    ) -> Result<Self, CheckpointFilePathsError> {
        let mut declared_paths = BTreeSet::new();

        files
            .iter()
            .map(
                |&CheckpointFile {
                     path_in_checkpoint,
                     role,
                 }| {
                    if !declared_paths.insert(path_in_checkpoint) {
                        return Err(CheckpointFilePathsError::PathInCheckpointDeclaredTwice {
                            path_in_checkpoint,
                        });
                    }

                    let path = directory.join(path_in_checkpoint);

                    match fs::metadata(&path) {
                        Ok(metadata) if metadata.is_file() => Ok(CheckpointFilePath { role, path }),
                        Ok(_) => Err(CheckpointFilePathsError::CheckpointPathNotAFile { path }),
                        Err(source) => {
                            Err(CheckpointFilePathsError::CheckpointFileMetadataNotRead {
                                path,
                                source,
                            })
                        }
                    }
                },
            )
            .collect::<Result<Vec<CheckpointFilePath>, CheckpointFilePathsError>>()
            .map(|files| Self { files })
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
    use std::fs;
    use std::path::PathBuf;

    use tempfile::TempDir;

    use mist_huggingface_checkpoint_pin::checkpoint_file::CheckpointFile;
    use mist_huggingface_checkpoint_pin::checkpoint_file_role::CheckpointFileRole;
    use mist_huggingface_checkpoint_pin::huggingface_repository_kind::HuggingFaceRepositoryKind;
    use mist_huggingface_checkpoint_pin::huggingface_repository_pin::HuggingFaceRepositoryPin;
    use mist_huggingface_download::huggingface_downloader::HuggingFaceDownloader;
    use mist_model_architecture_qwen3_5_tests::tiny_qwen3_5_architecture::tiny_qwen3_5_architecture;
    use mist_model_checkpoint::model_checkpoint::ModelCheckpoint;
    use mist_model_checkpoint::quantized_model_checkpoint::QuantizedModelCheckpoint;
    use mist_model_variant_qwen3_5_0_8b_tests::qwen3_5_0_8b_pin_restricted_to_file::qwen3_5_0_8b_pin_restricted_to_file;

    use super::CheckpointFilePaths;
    use crate::checkpoint_file_path::CheckpointFilePath;
    use crate::checkpoint_file_paths_error::CheckpointFilePathsError;
    use crate::checkpoint_location::CheckpointLocation;

    fn pin_of_files(files: Vec<CheckpointFile>) -> HuggingFaceRepositoryPin {
        HuggingFaceRepositoryPin {
            repository_kind: HuggingFaceRepositoryKind::Model,
            owner: "owner",
            repository_name: "repository",
            commit_sha: "commit",
            files,
        }
    }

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

    fn tokenizer_file() -> CheckpointFile {
        CheckpointFile {
            path_in_checkpoint: "tokenizer.json",
            role: CheckpointFileRole::Tokenizer,
        }
    }

    #[test]
    fn quantized_checkpoint_is_not_looked_up_in_the_cache() {
        assert!(matches!(
            CheckpointFilePaths::locate(
                &ModelCheckpoint::Quantized(QuantizedModelCheckpoint {
                    source_pins: vec![pin_of_files(vec![tokenizer_file()])],
                    source_architecture: &tiny_qwen3_5_architecture(),
                    records_pin: pin_of_files(Vec::new()),
                    files: vec![tokenizer_file()],
                }),
                &CheckpointLocation::HuggingFaceCache,
            ),
            Err(CheckpointFilePathsError::QuantizedCheckpointGivenHuggingFaceCacheLocation)
        ));
    }

    #[test]
    fn cached_pins_resolve_to_the_downloaded_files() {
        let license = qwen3_5_0_8b_pin_restricted_to_file("LICENSE");
        let downloaded = HuggingFaceDownloader::new()
            .unwrap()
            .download_into_cache(&license)
            .unwrap();

        assert_eq!(
            CheckpointFilePaths::locate(
                &ModelCheckpoint::Published(vec![license]),
                &CheckpointLocation::HuggingFaceCache
            )
            .unwrap(),
            CheckpointFilePaths::from(vec![downloaded])
        );
    }

    #[test]
    fn declared_files_resolve_inside_the_checkpoint_directory() {
        let directory = TempDir::new().unwrap();

        fs::create_dir(directory.path().join("backbone")).unwrap();
        fs::write(directory.path().join("backbone/model.safetensors"), []).unwrap();
        fs::write(directory.path().join("tokenizer.json"), []).unwrap();

        assert_eq!(
            CheckpointFilePaths::locate(
                &ModelCheckpoint::Published(vec![pin_of_files(vec![
                    CheckpointFile {
                        path_in_checkpoint: "backbone/model.safetensors",
                        role: CheckpointFileRole::WeightsShard,
                    },
                    tokenizer_file(),
                ])]),
                &CheckpointLocation::Directory(directory.path().to_path_buf()),
            )
            .unwrap(),
            CheckpointFilePaths {
                files: vec![
                    CheckpointFilePath {
                        role: CheckpointFileRole::WeightsShard,
                        path: directory.path().join("backbone/model.safetensors"),
                    },
                    CheckpointFilePath {
                        role: CheckpointFileRole::Tokenizer,
                        path: directory.path().join("tokenizer.json"),
                    },
                ],
            }
        );
    }

    #[test]
    fn quantized_checkpoint_resolves_its_own_files_not_its_sources_inside_its_directory() {
        let directory = TempDir::new().unwrap();

        fs::write(directory.path().join("tokenizer.json"), []).unwrap();

        assert_eq!(
            CheckpointFilePaths::locate(
                &ModelCheckpoint::Quantized(QuantizedModelCheckpoint {
                    source_pins: vec![pin_of_files(vec![CheckpointFile {
                        path_in_checkpoint: "source.safetensors",
                        role: CheckpointFileRole::WeightsShard,
                    }])],
                    source_architecture: &tiny_qwen3_5_architecture(),
                    records_pin: pin_of_files(Vec::new()),
                    files: vec![tokenizer_file()],
                }),
                &CheckpointLocation::Directory(directory.path().to_path_buf()),
            )
            .unwrap(),
            CheckpointFilePaths {
                files: vec![CheckpointFilePath {
                    role: CheckpointFileRole::Tokenizer,
                    path: directory.path().join("tokenizer.json"),
                }],
            }
        );
    }

    #[test]
    fn declared_path_holding_a_directory_is_not_a_file() {
        let directory = TempDir::new().unwrap();

        fs::create_dir(directory.path().join("tokenizer.json")).unwrap();

        assert!(matches!(
            CheckpointFilePaths::locate(
                &ModelCheckpoint::Published(vec![pin_of_files(vec![tokenizer_file()])]),
                &CheckpointLocation::Directory(directory.path().to_path_buf()),
            ),
            Err(CheckpointFilePathsError::CheckpointPathNotAFile { path })
                if path == directory.path().join("tokenizer.json")
        ));
    }

    #[test]
    fn declared_file_missing_from_the_directory_has_no_readable_metadata() {
        let directory = TempDir::new().unwrap();

        assert!(matches!(
            CheckpointFilePaths::locate(
                &ModelCheckpoint::Published(vec![pin_of_files(vec![tokenizer_file()])]),
                &CheckpointLocation::Directory(directory.path().to_path_buf()),
            ),
            Err(CheckpointFilePathsError::CheckpointFileMetadataNotRead { path, .. })
                if path == directory.path().join("tokenizer.json")
        ));
    }

    #[test]
    fn path_declared_by_two_pins_is_ambiguous_in_a_directory() {
        let directory = TempDir::new().unwrap();

        fs::write(directory.path().join("tokenizer.json"), []).unwrap();

        assert!(matches!(
            CheckpointFilePaths::locate(
                &ModelCheckpoint::Published(vec![
                    pin_of_files(vec![tokenizer_file()]),
                    pin_of_files(vec![tokenizer_file()])
                ]),
                &CheckpointLocation::Directory(directory.path().to_path_buf()),
            ),
            Err(CheckpointFilePathsError::PathInCheckpointDeclaredTwice {
                path_in_checkpoint: "tokenizer.json"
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
    fn uncached_pin_is_not_read_from_the_huggingface_cache() {
        assert!(matches!(
            CheckpointFilePaths::locate(
                &ModelCheckpoint::Published(vec![qwen3_5_0_8b_pin_restricted_to_file(
                    "file-never-requested-from-the-hub"
                )]),
                &CheckpointLocation::HuggingFaceCache
            ),
            Err(CheckpointFilePathsError::CheckpointNotReadFromHuggingFaceCache(_))
        ));
    }
}
