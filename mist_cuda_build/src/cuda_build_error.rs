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
    #[error("the directory of nvcc's temporary files cannot be created before compiling")]
    NvccTemporaryDirectoryNotCreated(#[source] io::Error),
    #[error("the directory of nvcc's temporary files cannot be removed after compiling")]
    NvccTemporaryDirectoryNotRemoved(#[source] io::Error),
    #[error("the directory of the kernel package cannot be read")]
    PackageDirectoryNotKnown(#[source] io::Error),
    #[error("the clang compile commands of the kernels cannot be serialized")]
    CompileCommandsNotSerialized(#[source] serde_json::Error),
    #[error("the clang compile commands of the kernels cannot be written")]
    CompileCommandsNotWritten(#[source] io::Error),
    #[error("the function names of the kernels cannot be written for the library")]
    KernelFunctionNamesNotWritten(#[source] io::Error),
}
