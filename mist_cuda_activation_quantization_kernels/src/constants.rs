use std::ffi::c_uint;

pub const ACTIVATION_QUANTIZATION_KERNEL_CLANG_COMPILATION_DATABASE: &str =
    include_str!(concat!(env!("OUT_DIR"), "/compile_commands.json"));
/// The build script's `FP8_E4M3_TOKEN_QUANTIZATION_MAX_INPUT_VECTORS_PER_THREAD` (`build/activation_quantization_kernel_cubins.rs`), whose doc states its source.
pub(crate) const FP8_E4M3_TOKEN_QUANTIZATION_MAX_INPUT_VECTORS_PER_THREAD: c_uint =
    include!(concat!(
        env!("OUT_DIR"),
        "/fp8_e4m3_token_quantization_max_input_vectors_per_thread.rs"
    ));
