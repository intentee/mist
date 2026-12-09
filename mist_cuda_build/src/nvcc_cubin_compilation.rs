use std::iter;
use std::path::Path;
use std::path::PathBuf;
use std::process::Command;

use crate::clang_compile_command::ClangCompileCommand;
use crate::clang_version::ClangVersion;
use crate::constants::PINNED_TOOLCHAIN_HEADER_PATH;
use crate::constants::SHARED_DEVICE_HEADERS_DIRECTORY;
use crate::cuda_build_error::CudaBuildError;
use crate::cuda_cpp_standard::CudaCppStandard;
use crate::cuda_gpu_architecture::CudaGpuArchitecture;
use crate::cuda_toolkit::CudaToolkit;
use crate::macro_definition::MacroDefinition;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NvccCubinCompilation {
    pub source_path: PathBuf,
    pub cubin_path: PathBuf,
    pub gpu_architecture: CudaGpuArchitecture,
    pub cuda_toolkit: CudaToolkit,
    pub cpp_standard: CudaCppStandard,
    pub system_include_directories: Vec<PathBuf>,
    pub macro_definitions: Vec<MacroDefinition>,
    pub temporary_directory: PathBuf,
}

impl NvccCubinCompilation {
    #[must_use]
    pub fn clang_compile_command(
        &self,
        directory: PathBuf,
        clang_version: ClangVersion,
    ) -> ClangCompileCommand {
        let file = directory.join(&self.source_path);

        ClangCompileCommand {
            arguments: [
                "clang++".to_owned(),
                "-x".to_owned(),
                "cuda".to_owned(),
                format!("--cuda-gpu-arch={}", self.gpu_architecture.nvcc_name()),
                "-nocudalib".to_owned(),
                "--no-cuda-version-check".to_owned(),
                format!("-std={}", self.cpp_standard.name()),
                "-include".to_owned(),
                PINNED_TOOLCHAIN_HEADER_PATH.to_owned(),
                "-I".to_owned(),
                SHARED_DEVICE_HEADERS_DIRECTORY.to_owned(),
            ]
            .into_iter()
            .chain(
                self.system_include_directories
                    .iter()
                    .flat_map(|system_include_directory| {
                        [
                            "-isystem".to_owned(),
                            directory
                                .join(system_include_directory)
                                .display()
                                .to_string(),
                        ]
                    }),
            )
            .chain(self.macro_arguments())
            .chain(
                [
                    MacroDefinition {
                        name: "MIST_CLANG_MAJOR".to_owned(),
                        value: i64::from(clang_version.major_version()),
                    },
                    MacroDefinition {
                        name: "MIST_CLANG_MINOR".to_owned(),
                        value: i64::from(clang_version.minor_version()),
                    },
                    MacroDefinition {
                        name: "MIST_CLANG_PATCHLEVEL".to_owned(),
                        value: i64::from(clang_version.patch_version()),
                    },
                ]
                .iter()
                .map(MacroDefinition::definition_argument),
            )
            .chain([file.display().to_string()])
            .collect(),
            directory,
            file,
        }
    }

    /// # Errors
    ///
    /// Returns the [`CudaBuildError`] of an nvcc that cannot be run or that rejects the source, warnings included, which a source asserting the pinned toolkit does when nvcc is another toolkit.
    pub fn compile(&self) -> Result<(), CudaBuildError> {
        let source_path = self.source_path.clone();

        Command::new("nvcc")
            .env("TMPDIR", &self.temporary_directory)
            .arg("--cubin")
            .arg(format!(
                "--gpu-architecture={}",
                self.gpu_architecture.nvcc_name()
            ))
            .arg(format!("--std={}", self.cpp_standard.name()))
            .arg("--pre-include")
            .arg(Path::new(PINNED_TOOLCHAIN_HEADER_PATH))
            .arg("-I")
            .arg(Path::new(SHARED_DEVICE_HEADERS_DIRECTORY))
            .args(
                self.system_include_directories
                    .iter()
                    .flat_map(|system_include_directory| {
                        ["-isystem".as_ref(), system_include_directory.as_os_str()]
                    }),
            )
            .args(self.macro_arguments())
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

    fn macro_arguments(&self) -> Vec<String> {
        iter::once(MacroDefinition {
            name: "MIST_CUDART_VERSION".to_owned(),
            value: i64::from(self.cuda_toolkit.cudart_version()),
        })
        .chain(self.macro_definitions.iter().cloned())
        .map(|macro_definition| macro_definition.definition_argument())
        .collect()
    }
}
