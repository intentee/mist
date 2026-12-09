use std::path::Path;
use std::path::PathBuf;
use std::process::Command;

use mist_cuda_cubin_kernel_launcher::constants::CUBIN_CUDA_MAJOR_VERSION;
use mist_cuda_cubin_kernel_launcher::constants::CUBIN_CUDA_MINOR_VERSION;
use mist_cuda_cubin_kernel_launcher::constants::MAX_THREADS_PER_BLOCK;
use mist_cuda_cubin_kernel_launcher::constants::RESERVED_SHARED_MEMORY_BYTES_PER_BLOCK;
use mist_cuda_cubin_kernel_launcher::constants::SHARED_MEMORY_BYTES_PER_MULTIPROCESSOR;
use mist_cuda_kernel_buffer_argument_checks::constants::VECTOR_ACCESS_BYTES;
use mist_dtype_f4_e2m1::reciprocal_of_largest_e2m1_magnitude::reciprocal_of_largest_e2m1_magnitude;
use mist_dtype_f8_e4m3::f8_e4m3_dtype::F8E4m3Dtype;
use mist_fp8_e4m3_token_quantization::fp8_e4m3_token_row::Fp8E4m3TokenRow;

use crate::clang_compile_command::ClangCompileCommand;
use crate::clang_version::ClangVersion;
use crate::constants::PINNED_TOOLCHAIN_HEADER_PATH;
use crate::constants::SHARED_DEVICE_HEADERS_DIRECTORY;
use crate::cuda_build_error::CudaBuildError;
use crate::cuda_cpp_standard::CudaCppStandard;
use crate::cuda_gpu_architecture::CudaGpuArchitecture;
use crate::macro_definition::MacroDefinition;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NvccCubinCompilation {
    pub source_path: PathBuf,
    pub cubin_path: PathBuf,
    pub gpu_architecture: CudaGpuArchitecture,
    pub cpp_standard: CudaCppStandard,
    pub include_directories: Vec<PathBuf>,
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
                self.include_directories
                    .iter()
                    .flat_map(|include_directory| {
                        [
                            "-I".to_owned(),
                            directory.join(include_directory).display().to_string(),
                        ]
                    }),
            )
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
                        name: "MIST_CLANG_MAJOR",
                        value: clang_version.major_version(),
                    },
                    MacroDefinition {
                        name: "MIST_CLANG_MINOR",
                        value: clang_version.minor_version(),
                    },
                    MacroDefinition {
                        name: "MIST_CLANG_PATCHLEVEL",
                        value: clang_version.patch_version(),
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
                self.include_directories
                    .iter()
                    .flat_map(|include_directory| ["-I".as_ref(), include_directory.as_os_str()]),
            )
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
        [
            MacroDefinition {
                name: "MIST_CUDART_VERSION",
                value: u32::from(CUBIN_CUDA_MAJOR_VERSION)
                    .saturating_mul(1_000)
                    .saturating_add(u32::from(CUBIN_CUDA_MINOR_VERSION).saturating_mul(10)),
            },
            MacroDefinition {
                name: "MIST_MAX_THREADS_PER_BLOCK",
                value: MAX_THREADS_PER_BLOCK,
            },
            MacroDefinition {
                name: "MIST_RESERVED_SHARED_MEMORY_BYTES_PER_BLOCK",
                value: RESERVED_SHARED_MEMORY_BYTES_PER_BLOCK,
            },
            MacroDefinition {
                name: "MIST_SHARED_MEMORY_BYTES_PER_MULTIPROCESSOR",
                value: SHARED_MEMORY_BYTES_PER_MULTIPROCESSOR,
            },
            MacroDefinition {
                name: "MIST_VECTOR_ACCESS_BYTES",
                value: u32::from(VECTOR_ACCESS_BYTES),
            },
            MacroDefinition {
                name: "MIST_FP8_E4M3_MAX_FINITE_MAGNITUDE_F32_BITS",
                value: F8E4m3Dtype::max_finite_magnitude().to_bits(),
            },
            MacroDefinition {
                name: "MIST_FP8_E4M3_MINIMUM_ALLOWED_TOKEN_SCALE_F32_BITS",
                value: Fp8E4m3TokenRow::minimum_allowed_scale().to_bits(),
            },
            MacroDefinition {
                name: "MIST_NVFP4_RECIPROCAL_OF_LARGEST_E2M1_MAGNITUDE_F32_BITS",
                value: reciprocal_of_largest_e2m1_magnitude().to_bits(),
            },
        ]
        .into_iter()
        .chain(self.macro_definitions.iter().copied())
        .map(|macro_definition| macro_definition.definition_argument())
        .collect()
    }
}
