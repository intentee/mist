use std::io;
use std::path::PathBuf;
use std::process::ExitStatus;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum CudaBuildError {
    #[error("nvcc does not compile {}: {status}", source_path.display())]
    SourceNotCompiled {
        source_path: PathBuf,
        status: ExitStatus,
    },
    #[error("nvcc cannot be run")]
    NvccNotRunnable(#[source] io::Error),
}
