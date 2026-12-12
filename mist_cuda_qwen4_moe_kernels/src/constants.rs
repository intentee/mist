pub const QWEN4_MOE_KERNEL_CLANG_COMPILATION_DATABASE: &str =
    include_str!(concat!(env!("OUT_DIR"), "/compile_commands.json"));

/// Maximum routed experts supported by `qwen4_route_tokens`.
pub const QWEN4_MOE_MAX_EXPERTS: u32 = 1_024;
/// Maximum active routed experts per token supported by `qwen4_route_tokens`.
pub const QWEN4_MOE_MAX_EXPERTS_PER_TOKEN: u32 = 16;
/// Output columns processed per block by `qwen4_bf16_expert_linear_*`.
pub const QWEN4_MOE_BF16_OUTPUT_COLUMNS_PER_BLOCK: u32 = 8;
/// Threads per block for `qwen4_add_gated_shared_expert` and BF16 expert linear kernels.
pub const QWEN4_MOE_BLOCK_THREADS: u32 = 256;
