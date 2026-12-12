pub const LOGIT_SAMPLING_KERNEL_CLANG_COMPILATION_DATABASE: &str =
    include_str!(concat!(env!("OUT_DIR"), "/compile_commands.json"));

pub const ROW_SAMPLING_CONFIG_BYTE_COUNT: usize = 48;
pub const SAMPLED_LOGIT_RECORD_BYTE_COUNT: usize = 16;
pub const SAMPLING_BLOCK_THREADS: u32 = 256;
