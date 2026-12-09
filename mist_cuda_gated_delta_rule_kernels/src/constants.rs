use std::ffi::c_uint;
use std::num::NonZeroU32;

/// Threads of one convolution channel block: 2,048-token prefills measured fastest at 128 against 256, 512 and 1,024 (TODO.md, "Convolution channel blocks of 128 threads").
pub(crate) const CONVOLUTION_CHANNEL_BLOCK_THREADS: c_uint = 128;
/// The build script's `DELTA_RULE_TILE_COLUMNS` (`build/gated_delta_rule_kernel_cubins.rs`), whose doc states its source.
pub(crate) const DELTA_RULE_TILE_COLUMNS: NonZeroU32 =
    include!(concat!(env!("OUT_DIR"), "/delta_rule_tile_columns.rs"));
/// The build script's `DELTA_RULE_WARPS_PER_TILE` (`build/gated_delta_rule_kernel_cubins.rs`), whose doc states its source.
pub(crate) const DELTA_RULE_WARPS_PER_TILE: NonZeroU32 =
    include!(concat!(env!("OUT_DIR"), "/delta_rule_warps_per_tile.rs"));
/// The build script's `DELTA_RULE_BF16_PER_SMALLEST_STAGED_COPY` (`build/gated_delta_rule_kernel_cubins.rs`), whose doc states its source.
pub(crate) const DELTA_RULE_BF16_PER_SMALLEST_STAGED_COPY: u32 = include!(concat!(
    env!("OUT_DIR"),
    "/delta_rule_bf16_per_smallest_staged_copy.rs"
));
/// The build script's `DELTA_RULE_LARGEST_STAGED_COPY_BYTES` (`build/gated_delta_rule_kernel_cubins.rs`), whose doc states its source.
pub(crate) const DELTA_RULE_LARGEST_STAGED_COPY_BYTES: u32 = include!(concat!(
    env!("OUT_DIR"),
    "/delta_rule_largest_staged_copy_bytes.rs"
));
/// The build script's `DELTA_RULE_VALUE_HEADS_PER_QUERY_KEY_HEAD_CAPACITY` (`build/gated_delta_rule_kernel_cubins.rs`), whose doc states its source.
pub(crate) const DELTA_RULE_VALUE_HEADS_PER_QUERY_KEY_HEAD_CAPACITY: u32 = include!(concat!(
    env!("OUT_DIR"),
    "/delta_rule_value_heads_per_query_key_head_capacity.rs"
));
/// The build script's `DELTA_RULE_MAX_KEY_DIMENSION` (`build/gated_delta_rule_kernel_cubins.rs`), whose doc states its source.
pub(crate) const DELTA_RULE_MAX_KEY_DIMENSION: c_uint =
    include!(concat!(env!("OUT_DIR"), "/delta_rule_max_key_dimension.rs"));
/// The build script's `CONVOLUTION_TOKEN_CHUNK_TOKENS` (`build/gated_delta_rule_kernel_cubins.rs`), whose doc states its source.
pub(crate) const CONVOLUTION_TOKEN_CHUNK_TOKENS: c_uint = include!(concat!(
    env!("OUT_DIR"),
    "/convolution_token_chunk_tokens.rs"
));
/// The build script's `CONVOLUTION_MAX_KERNEL_SIZE` (`build/gated_delta_rule_kernel_cubins.rs`), whose doc states its source.
pub(crate) const CONVOLUTION_MAX_KERNEL_SIZE: c_uint =
    include!(concat!(env!("OUT_DIR"), "/convolution_max_kernel_size.rs"));
/// The build script's `DELTA_RULE_CHUNK_TOKENS` (`build/gated_delta_rule_kernel_cubins.rs`), whose doc states its source.
pub(crate) const DELTA_RULE_CHUNK_TOKENS: NonZeroU32 =
    include!(concat!(env!("OUT_DIR"), "/tokens_per_delta_rule_chunk.rs"));
pub const GATED_DELTA_RULE_KERNEL_CLANG_COMPILATION_DATABASE: &str =
    include_str!(concat!(env!("OUT_DIR"), "/compile_commands.json"));
