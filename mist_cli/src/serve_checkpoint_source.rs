use std::path::Path;
use std::path::PathBuf;
use std::slice;

use mist_checkpoint_location::checkpoint_location::CheckpointLocation;
use mist_huggingface_download::huggingface_downloader::HuggingFaceDownloader;
use mist_huggingface_pinned_repository::huggingface_repository_pin::HuggingFaceRepositoryPin;
use mist_resolved_checkpoint_files::checkpoint_file_paths::CheckpointFilePaths;

use crate::mist_command_error::MistCommandError;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ServeCheckpointSource {
    Directory(PathBuf),
    HuggingFaceCacheOrDownload,
}

impl ServeCheckpointSource {
    #[must_use]
    pub fn from_optional_directory(checkpoint_dir: Option<&Path>) -> Self {
        checkpoint_dir.map_or(Self::HuggingFaceCacheOrDownload, |path| {
            Self::Directory(path.to_path_buf())
        })
    }

    pub fn resolve(
        &self,
        repository_pin: &HuggingFaceRepositoryPin,
    ) -> Result<CheckpointFilePaths, MistCommandError> {
        match self {
            Self::Directory(directory) => CheckpointLocation::Directory(directory.clone())
                .checkpoint_file_paths(slice::from_ref(repository_pin))
                .map_err(MistCommandError::CheckpointLocation),
            Self::HuggingFaceCacheOrDownload => HuggingFaceDownloader::new()
                .and_then(|downloader| downloader.download_into_cache(repository_pin))
                .map(|local_checkpoint| {
                    CheckpointLocation::file_paths_of_local_checkpoint_files(vec![local_checkpoint])
                })
                .map_err(MistCommandError::Download),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use tempfile::TempDir;

    use mist_huggingface_pinned_repository::checkpoint_file::CheckpointFile;
    use mist_huggingface_pinned_repository::checkpoint_file_role::CheckpointFileRole;
    use mist_huggingface_pinned_repository::huggingface_repository_kind::HuggingFaceRepositoryKind;
    use mist_huggingface_pinned_repository::huggingface_repository_pin::HuggingFaceRepositoryPin;

    use super::ServeCheckpointSource;
    use crate::mist_command_error::MistCommandError;

    fn tokenizer_only_pin() -> HuggingFaceRepositoryPin {
        HuggingFaceRepositoryPin {
            repository_kind: HuggingFaceRepositoryKind::Model,
            owner: "owner",
            repository_name: "repository",
            commit_sha: "0000000000000000000000000000000000000000",
            files: vec![CheckpointFile {
                path_in_checkpoint: "tokenizer-compat/tokenizer.json",
                role: CheckpointFileRole::Tokenizer,
            }],
        }
    }

    #[test]
    fn directory_source_resolves_pinned_files_without_hub_access() {
        let directory = TempDir::new().unwrap();
        let tokenizer_path = directory.path().join("tokenizer-compat/tokenizer.json");
        fs::create_dir_all(tokenizer_path.parent().unwrap()).unwrap();
        fs::write(&tokenizer_path, []).unwrap();

        let source = ServeCheckpointSource::from_optional_directory(Some(directory.path()));
        let resolved = source.resolve(&tokenizer_only_pin()).unwrap();
        assert_eq!(
            resolved
                .single_path_for_role(CheckpointFileRole::Tokenizer)
                .unwrap(),
            tokenizer_path
        );
    }

    #[test]
    fn directory_source_rejects_missing_pinned_files() {
        let empty_directory = TempDir::new().unwrap();
        let source = ServeCheckpointSource::from_optional_directory(Some(empty_directory.path()));

        assert!(matches!(
            source.resolve(&tokenizer_only_pin()),
            Err(MistCommandError::CheckpointLocation(_))
        ));
    }
}
