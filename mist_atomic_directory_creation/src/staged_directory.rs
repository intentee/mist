use std::fs;
use std::path::Path;
use std::path::PathBuf;

use rustix::fs::CWD;
use rustix::fs::RenameFlags;
use rustix::fs::renameat_with;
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
    /// Returns [`StagedDirectoryError::StagingDirectoryNotRenamed`] when the staging directory cannot be renamed to the target directory, which includes a target directory that exists by then, even an empty one; the staging directory is removed.
    pub fn renamed_to_target_directory(self) -> Result<(), StagedDirectoryError> {
        renameat_with(
            CWD,
            self.staging.path(),
            CWD,
            &self.target_directory,
            RenameFlags::NOREPLACE,
        )
        .map_err(|source| StagedDirectoryError::StagingDirectoryNotRenamed {
            staging: self.staging.path().to_path_buf(),
            target_directory: self.target_directory.clone(),
            source: source.into(),
        })
        .map(|()| drop(self.staging.keep()))
    }

    #[must_use]
    pub fn staging_path(&self) -> &Path {
        self.staging.path()
    }

    fn copy_into(
        staging: &TempDir,
        StagedFileCopy {
            source_path,
            path_in_directory,
        }: &StagedFileCopy,
    ) -> Result<(), StagedDirectoryError> {
        let staged_path = staging.path().join(path_in_directory);

        staged_path
            .parent()
            .map_or(Ok(()), fs::create_dir_all)
            .and_then(|()| fs::copy(source_path, &staged_path).map(drop))
            .map_err(|source| StagedDirectoryError::FileNotCopied {
                source_path: source_path.clone(),
                staged_path,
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
