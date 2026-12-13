pub const QWEN4_MTP_CHAIN_KERNEL_CLANG_COMPILATION_DATABASE: &str =
    include_str!(concat!(env!("OUT_DIR"), "/compile_commands.json"));

pub const MTP_CHAIN_BLOCK_THREADS: u32 = 256;
pub const MTP_CHAIN_SAMPLED_RECORD_U32_WORDS: u32 = 4;
pub const MTP_CHAIN_SAMPLING_CONFIG_U32_WORDS: u32 = 12;
