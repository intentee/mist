pub const QWEN4_PLE_KERNEL_CLANG_COMPILATION_DATABASE: &str =
    include_str!(concat!(env!("OUT_DIR"), "/compile_commands.json"));
pub const MAX_PLE_CONV_KERNEL_SIZE: u32 = 8;
pub const MAX_PLE_CONV_STATE_LENGTH: u32 = 16;
