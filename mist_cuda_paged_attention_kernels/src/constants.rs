use std::num::NonZeroU32;

use crate::attention_tiling::AttentionTiling;

/// The build script's `ATTENTION_*` constants (`build/paged_attention_kernel_cubins.rs`), whose docs state their sources.
pub(crate) const ATTENTION_TILING: AttentionTiling =
    include!(concat!(env!("OUT_DIR"), "/attention_tiling.rs"));
pub const PAGED_ATTENTION_KERNEL_CLANG_COMPILATION_DATABASE: &str =
    include_str!(concat!(env!("OUT_DIR"), "/compile_commands.json"));
