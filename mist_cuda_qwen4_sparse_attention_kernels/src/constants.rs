pub const QWEN4_SPARSE_ATTENTION_KERNEL_CLANG_COMPILATION_DATABASE: &str =
    include_str!(concat!(env!("OUT_DIR"), "/compile_commands.json"));
pub const QSA_MAX_HEAD_DIM: u32 = 256;
pub const QSA_MAX_INDEX_HEAD_DIM: u32 = 128;
pub const QSA_MAX_INDEX_HEADS: u32 = 4;
pub const QSA_MAX_COMPRESS_RATIO: u32 = 8;
pub const QSA_MAX_GROUP_BUDGET: u32 = 512;
