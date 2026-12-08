use std::io;
use std::path::PathBuf;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum StagedDirectoryError {
    #[error("the source file {} cannot be copied to {}", source_path.display(), staged_path.display())]
    FileNotCopied {
        source_path: PathBuf,
        staged_path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("no staging directory can be created in {}", parent.display())]
    StagingDirectoryNotCreated {
        parent: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("the staging directory {} cannot be renamed to {}, which must not exist", staging.display(), target_directory.display())]
    StagingDirectoryNotRenamed {
        staging: PathBuf,
        target_directory: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("the directory {} exists already; staged files go into a new one", path.display())]
    TargetDirectoryExists { path: PathBuf },
    #[error("the directory {} cannot be inspected", path.display())]
    TargetDirectoryNotInspectable {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("the directory {} has no parent directory to stage files next to", path.display())]
    TargetDirectoryWithoutParent { path: PathBuf },
}
