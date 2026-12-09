use crate::column_gram_kernel_shapes::ColumnGramKernelShapes;

/// The build script's `GRAM_*` shape constants (`build/quantization_calibration_kernel_cubins.rs`), whose docs state their sources.
pub(crate) const COLUMN_GRAM_KERNEL_SHAPES: ColumnGramKernelShapes =
    include!(concat!(env!("OUT_DIR"), "/column_gram_kernel_shapes.rs"));
/// The alignment of the f64 values a kernel loads and stores: CUDA accesses an 8-byte word only at an address that is a multiple of its size (CUDA C++ Programming Guide, "Device Memory Accesses"), and a misaligned one fails the kernel.
pub(crate) const F64_ALIGNMENT_BYTES: u64 = 8;
pub const QUANTIZATION_CALIBRATION_KERNEL_CLANG_COMPILATION_DATABASE: &str =
    include_str!(concat!(env!("OUT_DIR"), "/compile_commands.json"));
