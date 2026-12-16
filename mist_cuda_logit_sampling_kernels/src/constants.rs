pub const LOGIT_SAMPLING_KERNEL_CLANG_COMPILATION_DATABASE: &str =
    include_str!(concat!(env!("OUT_DIR"), "/compile_commands.json"));

pub const PASS1_PARTIAL_BYTE_COUNT: usize = 280;
pub const ROW_SAMPLING_CONFIG_BYTE_COUNT: usize = 48;
pub const SAMPLED_LOGIT_RECORD_BYTE_COUNT: usize = 16;
pub const SAMPLING_BLOCK_THREADS: u32 = 256;
pub const SAMPLING_PASS1_MAX_SPLIT_COUNT: u32 = 32;
pub const SAMPLING_SPLIT_MAX_ROWS: u32 = 16;
pub const SAMPLING_SPLIT_MIN_VOCAB_WIDTH: u32 = 8_192;
