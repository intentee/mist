use crate::mixture_of_experts_limits::MixtureOfExpertsLimits;
use crate::nvfp4_expert_tile::Nvfp4ExpertTile;

/// The build script's `MAX_EXPERT_COUNT` and `MAX_EXPERTS_PER_TOKEN` (`build/routed_experts_kernel_cubins.rs`), whose docs state their sources.
pub(crate) const MIXTURE_OF_EXPERTS_LIMITS: MixtureOfExpertsLimits =
    include!(concat!(env!("OUT_DIR"), "/mixture_of_experts_limits.rs"));
/// The build script's `NVFP4_EXPERT_TILE_*` constants and the tile shapes they extend (`build/routed_experts_kernel_cubins.rs`), whose docs state their sources.
pub(crate) const NVFP4_EXPERT_TILE: Nvfp4ExpertTile =
    include!(concat!(env!("OUT_DIR"), "/nvfp4_expert_tile.rs"));
pub const ROUTED_EXPERTS_KERNEL_CLANG_COMPILATION_DATABASE: &str =
    include_str!(concat!(env!("OUT_DIR"), "/compile_commands.json"));
