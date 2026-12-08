use std::io;
use std::path::PathBuf;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum StagedDirectoryError {
    #[error("the source file {} cannot be copied to {}", source_path.display(), path.display())]
    FileNotCopied {
        source_path: PathBuf,
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("no staging directory can be created in {}", parent.display())]
    StagingDirectoryNotCreated {
        parent: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("the staging directory {} cannot be moved to {}", staging.display(), target_directory.display())]
    StagingDirectoryNotMoved {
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
