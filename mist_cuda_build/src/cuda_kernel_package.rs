use std::fs;
use std::path::Path;
use std::path::PathBuf;

use crate::clang_compile_command::ClangCompileCommand;
use crate::clang_version::ClangVersion;
use crate::constants::SHARED_DEVICE_HEADERS_DIRECTORY;
use crate::cuda_build_error::CudaBuildError;
use crate::cuda_cpp_standard::CudaCppStandard;
use crate::cuda_gpu_architecture::CudaGpuArchitecture;
use crate::cuda_toolkit::CudaToolkit;
use crate::macro_definition::MacroDefinition;
use crate::nvcc_cubin_compilation::NvccCubinCompilation;

/// The kernels of one package, each `kernels/<name>.cu` holding the `extern "C"` function `<name>`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CudaKernelPackage {
    pub kernel_names: Vec<&'static str>,
    pub include_directories: Vec<PathBuf>,
    pub system_include_directories: Vec<PathBuf>,
    pub macro_definitions: Vec<MacroDefinition>,
}

impl CudaKernelPackage {
    /// Tells cargo to rerun the build when a kernel source, an include directory, a system include directory or the pinned toolchain header changes, compiles every kernel into `<name>.cubin` in `out_dir`, and writes the kernels' clang compile commands to `compile_commands.json` and a `kernel_function_name!` macro mapping each name to its function name to `kernel_function_names.rs` there.
    ///
    /// # Errors
    ///
    /// Returns the [`CudaBuildError`] of a kernel that does not compile, or of a directory or file that cannot be created, removed or written.
    pub fn build(&self, cuda_toolkit: CudaToolkit, out_dir: &Path) -> Result<(), CudaBuildError> {
        self.declare_rerun_inputs();

        let temporary_directory = out_dir.join("nvcc-temporary-files");
        let compilations: Vec<NvccCubinCompilation> = self
            .kernel_names
            .iter()
            .map(|kernel_name| NvccCubinCompilation {
                source_path: PathBuf::from("kernels").join(format!("{kernel_name}.cu")),
                cubin_path: out_dir.join(format!("{kernel_name}.cubin")),
                gpu_architecture: CudaGpuArchitecture::Sm120a,
                cuda_toolkit,
                cpp_standard: CudaCppStandard::Cpp17,
                include_directories: self.include_directories.clone(),
                system_include_directories: self.system_include_directories.clone(),
                macro_definitions: self.macro_definitions.clone(),
                temporary_directory: temporary_directory.clone(),
            })
            .collect();

        fs::create_dir_all(&temporary_directory)
            .map_err(CudaBuildError::NvccTemporaryDirectoryNotCreated)
            .and_then(|()| {
                let compiled = compilations
                    .iter()
                    .try_for_each(NvccCubinCompilation::compile);
                let temporary_directory_removed = fs::remove_dir_all(&temporary_directory)
                    .map_err(CudaBuildError::NvccTemporaryDirectoryNotRemoved);

                compiled.and(temporary_directory_removed)
            })
            .and_then(|()| {
                std::env::current_dir().map_err(CudaBuildError::PackageDirectoryNotKnown)
            })
            .and_then(|package_directory| {
                serde_json::to_vec_pretty(
                    &compilations
                        .iter()
                        .map(|compilation| {
                            compilation.clang_compile_command(
                                package_directory.clone(),
                                ClangVersion::Clang22_1_8,
                            )
                        })
                        .collect::<Vec<ClangCompileCommand>>(),
                )
                .map_err(CudaBuildError::CompileCommandsNotSerialized)
            })
            .and_then(|compile_commands| {
                fs::write(out_dir.join("compile_commands.json"), compile_commands)
                    .map_err(CudaBuildError::CompileCommandsNotWritten)
            })
            .and_then(|()| self.write_kernel_function_names(out_dir))
    }

    fn declare_rerun_inputs(&self) {
        println!("cargo::rerun-if-changed=kernels");
        println!("cargo::rerun-if-changed={SHARED_DEVICE_HEADERS_DIRECTORY}");
        self.include_directories
            .iter()
            .chain(&self.system_include_directories)
            .for_each(|directory| println!("cargo::rerun-if-changed={}", directory.display()));
    }

    fn write_kernel_function_names(&self, out_dir: &Path) -> Result<(), CudaBuildError> {
        fs::write(
            out_dir.join("kernel_function_names.rs"),
            format!(
                "macro_rules! kernel_function_name {{\n{}}}\n",
                self.kernel_names
                    .iter()
                    .map(|kernel_name| {
                        [
                            "    (\"",
                            kernel_name,
                            "\") => { c\"",
                            kernel_name,
                            "\" };\n",
                        ]
                        .concat()
                    })
                    .collect::<String>()
            ),
        )
        .map_err(CudaBuildError::KernelFunctionNamesNotWritten)
    }
}
