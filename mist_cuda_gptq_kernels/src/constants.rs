use crate::gptq_kernel_shapes::GptqKernelShapes;

/// The build script's GPTQ kernel shapes (`build/gptq_kernel_cubins.rs`), whose docs state their sources.
pub const GPTQ_KERNEL_SHAPES: GptqKernelShapes =
    include!(concat!(env!("OUT_DIR"), "/gptq_kernel_shapes.rs"));
/// Bytes an f64 load must be aligned to: its size, 8 (CUDA C++ Programming Guide 13.2, "Size and Alignment Requirement").
pub const F64_ALIGNMENT_BYTES: u64 = 8;
/// The clang compile commands of the GPTQ kernels, which the build script writes (`build/gptq_kernel_cubins.rs`).
pub const GPTQ_KERNEL_CLANG_COMPILATION_DATABASE: &str =
    include_str!(concat!(env!("OUT_DIR"), "/compile_commands.json"));
