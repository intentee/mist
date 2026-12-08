use std::fs;
use std::path::Path;
use std::path::PathBuf;

use tempfile::Builder;
use tempfile::TempDir;

use crate::constants::STAGING_DIRECTORY_PREFIX;
use crate::staged_directory_error::StagedDirectoryError;
use crate::staged_file_copy::StagedFileCopy;

#[derive(Debug)]
pub struct StagedDirectory {
    staging: TempDir,
    target_directory: PathBuf,
}

impl StagedDirectory {
    /// Creates a staging directory beside `target_directory` holding `copies`; dropping it removes the staging directory.
    ///
    /// # Errors
    ///
    /// Returns the [`StagedDirectoryError`] of a target directory that exists, cannot be inspected or has no parent, of a staging directory that cannot be created, or of a file that cannot be copied.
    pub fn with_copied_files_beside(
        target_directory: &Path,
        copies: &[StagedFileCopy],
    ) -> Result<Self, StagedDirectoryError> {
        Self::staging_beside(target_directory).and_then(|staging| {
            copies
                .iter()
                .try_for_each(|copy| Self::copy_into(&staging, copy))
                .map(|()| Self {
                    staging,
                    target_directory: target_directory.to_path_buf(),
                })
        })
    }

    /// # Errors
    ///
    /// Returns [`StagedDirectoryError::StagingDirectoryNotMoved`] when the staging directory cannot be renamed to the target directory, which removes the staging directory.
    pub fn moved_into_target_directory(self) -> Result<(), StagedDirectoryError> {
        fs::rename(self.staging.path(), &self.target_directory)
            .map_err(|source| StagedDirectoryError::StagingDirectoryNotMoved {
                staging: self.staging.path().to_path_buf(),
                target_directory: self.target_directory.clone(),
                source,
            })
            .map(|()| drop(self.staging.keep()))
    }

    #[must_use]
    pub fn path(&self) -> &Path {
        self.staging.path()
    }

    fn copy_into(
        staging: &TempDir,
        StagedFileCopy {
            source_path,
            path_in_directory,
        }: &StagedFileCopy,
    ) -> Result<(), StagedDirectoryError> {
        let path = staging.path().join(path_in_directory);

        path.parent()
            .map_or(Ok(()), fs::create_dir_all)
            .and_then(|()| fs::copy(source_path, &path).map(drop))
            .map_err(|source| StagedDirectoryError::FileNotCopied {
                source_path: source_path.clone(),
                path,
                source,
            })
    }

    fn staging_beside(target_directory: &Path) -> Result<TempDir, StagedDirectoryError> {
        target_directory
            .try_exists()
            .map_err(
                |source| StagedDirectoryError::TargetDirectoryNotInspectable {
                    path: target_directory.to_path_buf(),
                    source,
                },
            )
            .and_then(|exists| {
                if exists {
                    return Err(StagedDirectoryError::TargetDirectoryExists {
                        path: target_directory.to_path_buf(),
                    });
                }

                target_directory.parent().ok_or_else(|| {
                    StagedDirectoryError::TargetDirectoryWithoutParent {
                        path: target_directory.to_path_buf(),
                    }
                })
            })
            .and_then(|parent| {
                Builder::new()
                    .prefix(STAGING_DIRECTORY_PREFIX)
                    .tempdir_in(parent)
                    .map_err(|source| StagedDirectoryError::StagingDirectoryNotCreated {
                        parent: parent.to_path_buf(),
                        source,
                    })
            })
    }
}
