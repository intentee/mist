use std::path::PathBuf;
use std::process::Command;

use crate::cuda_build_error::CudaBuildError;
use crate::cuda_gpu_architecture::CudaGpuArchitecture;
use crate::cuda_toolkit::CudaToolkit;
use crate::nvcc_macro_definition::NvccMacroDefinition;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NvccCubinCompilation {
    pub source_path: PathBuf,
    pub cubin_path: PathBuf,
    pub gpu_architecture: CudaGpuArchitecture,
    pub cuda_toolkit: CudaToolkit,
    pub macro_definitions: Vec<NvccMacroDefinition>,
}

impl NvccCubinCompilation {
    /// # Errors
    ///
    /// Returns the [`CudaBuildError`] of an nvcc that cannot be run or that rejects the source, warnings included, which a source asserting the pinned toolkit does when nvcc is another toolkit.
    pub fn compile(&self) -> Result<(), CudaBuildError> {
        let source_path = self.source_path.clone();

        Command::new("nvcc")
            .arg("--cubin")
            .arg(format!(
                "--gpu-architecture={}",
                self.gpu_architecture.nvcc_name()
            ))
            .arg(format!(
                "--define-macro=MIST_CUDA_TOOLKIT_MAJOR={}",
                self.cuda_toolkit.major_version()
            ))
            .arg(format!(
                "--define-macro=MIST_CUDA_TOOLKIT_MINOR={}",
                self.cuda_toolkit.minor_version()
            ))
            .args(
                self.macro_definitions
                    .iter()
                    .map(NvccMacroDefinition::nvcc_argument),
            )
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
