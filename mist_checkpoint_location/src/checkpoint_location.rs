use std::collections::BTreeSet;
use std::fs;
use std::path::Path;
use std::path::PathBuf;

use mist_checkpoint_provenance_declaration::model_checkpoint::ModelCheckpoint;
use mist_huggingface_cache_lookup::huggingface_cache_lookup::HuggingFaceCacheLookup;
use mist_huggingface_cache_lookup::huggingface_cache_lookup_error::HuggingFaceCacheLookupError;
use mist_huggingface_hub_client::local_checkpoint_file::LocalCheckpointFile;
use mist_huggingface_hub_client::local_checkpoint_files::LocalCheckpointFiles;
use mist_huggingface_pinned_repository::checkpoint_file::CheckpointFile;
use mist_huggingface_pinned_repository::huggingface_repository_pin::HuggingFaceRepositoryPin;
use mist_resolved_checkpoint_files::checkpoint_file_path::CheckpointFilePath;
use mist_resolved_checkpoint_files::checkpoint_file_paths::CheckpointFilePaths;

use crate::checkpoint_location_error::CheckpointLocationError;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CheckpointLocation {
    Directory(PathBuf),
    HuggingFaceCache,
}

impl CheckpointLocation {
    /// # Errors
    ///
    /// Returns [`CheckpointLocationError::CheckpointNotReadFromHuggingFaceCache`] when a pinned file cannot be read from the Hugging Face cache: it is not cached, or the Hugging Face client cannot be initialized or cannot retrieve it.
    pub fn cached_file_paths(
        repository_pins: &[HuggingFaceRepositoryPin],
    ) -> Result<CheckpointFilePaths, CheckpointLocationError> {
        HuggingFaceCacheLookup::new()
            .and_then(|cache_lookup| {
                repository_pins
                    .iter()
                    .map(|repository_pin| cache_lookup.find_cached_checkpoint_files(repository_pin))
                    .collect::<Result<Vec<LocalCheckpointFiles>, HuggingFaceCacheLookupError>>()
            })
            .map(Self::file_paths_of_local_checkpoint_files)
            .map_err(CheckpointLocationError::CheckpointNotReadFromHuggingFaceCache)
    }

    /// # Errors
    ///
    /// Returns the [`CheckpointLocationError`] of a pinned file that cannot be read from the Hugging Face cache, of a quantized checkpoint paired with the Hugging Face cache location, or, in a directory, of a declared path that two files share, that cannot be read or that is not a file.
    pub fn checkpoint_file_paths(
        &self,
        checkpoint: &ModelCheckpoint<'_>,
    ) -> Result<CheckpointFilePaths, CheckpointLocationError> {
        match (self, checkpoint) {
            (Self::Directory(directory), _) => {
                Self::file_paths_in_directory(&checkpoint.files(), directory)
            }
            (Self::HuggingFaceCache, ModelCheckpoint::Published(pins)) => {
                Self::cached_file_paths(pins)
            }
            (Self::HuggingFaceCache, ModelCheckpoint::Quantized(_)) => {
                Err(CheckpointLocationError::QuantizedCheckpointGivenHuggingFaceCacheLocation)
            }
        }
    }

    #[must_use]
    pub fn file_paths_of_local_checkpoint_files(
        local_checkpoint_files: Vec<LocalCheckpointFiles>,
    ) -> CheckpointFilePaths {
        CheckpointFilePaths {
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

    fn file_paths_in_directory(
        files: &[CheckpointFile],
        directory: &Path,
    ) -> Result<CheckpointFilePaths, CheckpointLocationError> {
        let mut declared_paths = BTreeSet::new();

        files
            .iter()
            .map(
                |&CheckpointFile {
                     path_in_checkpoint,
                     role,
                 }| {
                    if !declared_paths.insert(path_in_checkpoint) {
                        return Err(CheckpointLocationError::PathInCheckpointDeclaredTwice {
                            path_in_checkpoint,
                        });
                    }

                    let path = directory.join(path_in_checkpoint);

                    match fs::metadata(&path) {
                        Ok(metadata) if metadata.is_file() => Ok(CheckpointFilePath { role, path }),
                        Ok(_) => Err(CheckpointLocationError::CheckpointPathNotAFile { path }),
                        Err(source) => {
                            Err(CheckpointLocationError::CheckpointFileMetadataNotRead {
                                path,
                                source,
                            })
                        }
                    }
                },
            )
            .collect::<Result<Vec<CheckpointFilePath>, CheckpointLocationError>>()
            .map(|files| CheckpointFilePaths { files })
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use tempfile::TempDir;

    use mist_checkpoint_provenance_declaration::model_checkpoint::ModelCheckpoint;
    use mist_checkpoint_provenance_declaration::quantized_model_checkpoint::QuantizedModelCheckpoint;
    use mist_huggingface_download::huggingface_downloader::HuggingFaceDownloader;
    use mist_huggingface_pinned_repository::checkpoint_file::CheckpointFile;
    use mist_huggingface_pinned_repository::checkpoint_file_role::CheckpointFileRole;
    use mist_huggingface_pinned_repository::huggingface_repository_kind::HuggingFaceRepositoryKind;
    use mist_huggingface_pinned_repository::huggingface_repository_pin::HuggingFaceRepositoryPin;
    use mist_model_architecture_qwen3_5_tests::tiny_qwen3_5_architecture::tiny_qwen3_5_architecture;
    use mist_resolved_checkpoint_files::checkpoint_file_path::CheckpointFilePath;
    use mist_resolved_checkpoint_files::checkpoint_file_paths::CheckpointFilePaths;
    use mist_single_file_huggingface_pin_fixture::qwen3_5_0_8b_pin_restricted_to_file::qwen3_5_0_8b_pin_restricted_to_file;

    use super::CheckpointLocation;
    use crate::checkpoint_location_error::CheckpointLocationError;

    fn pin_of_files(files: Vec<CheckpointFile>) -> HuggingFaceRepositoryPin {
        HuggingFaceRepositoryPin {
            repository_kind: HuggingFaceRepositoryKind::Model,
            owner: "owner",
            repository_name: "repository",
            commit_sha: "commit",
            files,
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
            CheckpointLocation::HuggingFaceCache.checkpoint_file_paths(
                &ModelCheckpoint::Quantized(QuantizedModelCheckpoint {
                    source_pins: vec![pin_of_files(vec![tokenizer_file()])],
                    source_architecture: &tiny_qwen3_5_architecture(),
                    records_pin: pin_of_files(Vec::new()),
                    files: vec![tokenizer_file()],
                }),
            ),
            Err(CheckpointLocationError::QuantizedCheckpointGivenHuggingFaceCacheLocation)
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
            CheckpointLocation::HuggingFaceCache
                .checkpoint_file_paths(&ModelCheckpoint::Published(vec![license]),)
                .unwrap(),
            CheckpointLocation::file_paths_of_local_checkpoint_files(vec![downloaded])
        );
    }

    #[test]
    fn declared_files_resolve_inside_the_checkpoint_directory() {
        let directory = TempDir::new().unwrap();

        fs::create_dir(directory.path().join("backbone")).unwrap();
        fs::write(directory.path().join("backbone/model.safetensors"), []).unwrap();
        fs::write(directory.path().join("tokenizer.json"), []).unwrap();

        assert_eq!(
            CheckpointLocation::Directory(directory.path().to_path_buf())
                .checkpoint_file_paths(&ModelCheckpoint::Published(vec![pin_of_files(vec![
                    CheckpointFile {
                        path_in_checkpoint: "backbone/model.safetensors",
                        role: CheckpointFileRole::WeightsShard,
                    },
                    tokenizer_file(),
                ])]),)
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
            CheckpointLocation::Directory(directory.path().to_path_buf())
                .checkpoint_file_paths(&ModelCheckpoint::Quantized(QuantizedModelCheckpoint {
                    source_pins: vec![pin_of_files(vec![CheckpointFile {
                        path_in_checkpoint: "source.safetensors",
                        role: CheckpointFileRole::WeightsShard,
                    }])],
                    source_architecture: &tiny_qwen3_5_architecture(),
                    records_pin: pin_of_files(Vec::new()),
                    files: vec![tokenizer_file()],
                }),)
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
            CheckpointLocation::Directory(directory.path().to_path_buf()).checkpoint_file_paths(
                &ModelCheckpoint::Published(vec![pin_of_files(vec![tokenizer_file()])]),
            ),
            Err(CheckpointLocationError::CheckpointPathNotAFile { path })
                if path == directory.path().join("tokenizer.json")
        ));
    }

    #[test]
    fn declared_file_missing_from_the_directory_has_no_readable_metadata() {
        let directory = TempDir::new().unwrap();

        assert!(matches!(
            CheckpointLocation::Directory(directory.path().to_path_buf()).checkpoint_file_paths(
                &ModelCheckpoint::Published(vec![pin_of_files(vec![tokenizer_file()])]),
            ),
            Err(CheckpointLocationError::CheckpointFileMetadataNotRead { path, .. })
                if path == directory.path().join("tokenizer.json")
        ));
    }

    #[test]
    fn path_declared_by_two_pins_is_ambiguous_in_a_directory() {
        let directory = TempDir::new().unwrap();

        fs::write(directory.path().join("tokenizer.json"), []).unwrap();

        assert!(matches!(
            CheckpointLocation::Directory(directory.path().to_path_buf()).checkpoint_file_paths(
                &ModelCheckpoint::Published(vec![
                    pin_of_files(vec![tokenizer_file()]),
                    pin_of_files(vec![tokenizer_file()])
                ]),
            ),
            Err(CheckpointLocationError::PathInCheckpointDeclaredTwice {
                path_in_checkpoint: "tokenizer.json"
            })
        ));
    }

    #[test]
    fn uncached_pin_is_not_read_from_the_huggingface_cache() {
        assert!(matches!(
            CheckpointLocation::HuggingFaceCache.checkpoint_file_paths(
                &ModelCheckpoint::Published(vec![qwen3_5_0_8b_pin_restricted_to_file(
                    "file-never-requested-from-the-hub"
                )]),
            ),
            Err(CheckpointLocationError::CheckpointNotReadFromHuggingFaceCache(_))
        ));
    }
}
