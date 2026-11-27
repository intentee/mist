use std::path::PathBuf;
use std::process::Command;

use crate::cuda_build_error::CudaBuildError;
use crate::cuda_gpu_architecture::CudaGpuArchitecture;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NvccCubinCompilation {
    pub source_path: PathBuf,
    pub cubin_path: PathBuf,
    pub gpu_architecture: CudaGpuArchitecture,
}

impl NvccCubinCompilation {
    /// # Errors
    ///
    /// Returns the [`CudaBuildError`] of an nvcc that cannot be run or that rejects the source, warnings included.
    pub fn compile(&self) -> Result<(), CudaBuildError> {
        let source_path = self.source_path.clone();

        Command::new("nvcc")
            .arg("--cubin")
            .arg(format!(
                "--gpu-architecture={}",
                self.gpu_architecture.nvcc_name()
            ))
            .args(["--Werror", "all-warnings", "--output-file"])
            .arg(&self.cubin_path)
            .arg(&self.source_path)
            .status()
            .map_err(CudaBuildError::NvccNotRunnable)
            .and_then(|status| {
                status
                    .success()
                    .then_some(())
                    .ok_or(CudaBuildError::SourceNotCompiled {
                        source_path,
                        status,
                    })
            })
    }
}
