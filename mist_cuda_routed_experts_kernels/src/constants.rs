use crate::mixture_of_experts_limits::MixtureOfExpertsLimits;
use crate::nvfp4_expert_tile::Nvfp4ExpertTile;

/// The build script's `MAX_EXPERT_COUNT` and `MAX_EXPERTS_PER_TOKEN` (`build/routed_experts_kernel_cubins.rs`), whose docs state their sources.
pub(crate) const MIXTURE_OF_EXPERTS_LIMITS: MixtureOfExpertsLimits =
    include!(concat!(env!("OUT_DIR"), "/mixture_of_experts_limits.rs"));
/// The build script's `NVFP4_EXPERT_TILE_*` constants and the tile shapes they extend (`build/routed_experts_kernel_cubins.rs`), whose docs state their sources.
pub(crate) const NVFP4_EXPERT_TILE: Nvfp4ExpertTile =
    include!(concat!(env!("OUT_DIR"), "/nvfp4_expert_tile.rs"));
pub const MULTI_BLOCK_EXPERT_GROUPING_MAX_BLOCKS: u32 = 16;
pub(crate) const MULTI_BLOCK_EXPERT_GROUPING_THREADS: u32 = 512;
pub(crate) const NVFP4_EXPERT_SMALL_M_COLUMNS: u32 = 32;
pub(crate) const NVFP4_EXPERT_SMALL_M_THREADS: u32 = 256;
pub const NVFP4_EXPERT_TMA_MIN_ASSIGNMENT_COUNT: u32 = 1_024;
pub(crate) const NVFP4_EXPERT_TMA_CHUNK_PACKED_BYTES: u32 = 128;
pub(crate) const NVFP4_EXPERT_TMA_CHUNK_SCALE_BYTES: u32 = 16;
pub(crate) const NVFP4_EXPERT_TMA_ALIGNMENT_BYTES: u32 = 16;
pub const ROUTED_EXPERTS_KERNEL_CLANG_COMPILATION_DATABASE: &str =
    include_str!(concat!(env!("OUT_DIR"), "/compile_commands.json"));
