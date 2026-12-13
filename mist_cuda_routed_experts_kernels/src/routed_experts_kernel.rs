use mist_cuda_cubin_kernel_launcher::cuda_kernel_family::CudaKernelFamily;
use mist_cuda_cubin_kernel_launcher::dynamic_shared_memory_sizing::DynamicSharedMemorySizing;
use mist_cuda_cubin_kernel_launcher::embedded_kernel_cubin::EmbeddedKernelCubin;

include!(concat!(env!("OUT_DIR"), "/kernel_function_names.rs"));

macro_rules! routed_experts_kernel_family {
    ([$($variant:ident => $kernel_name:tt),* $(,)?]) => {
        impl CudaKernelFamily for RoutedExpertsKernel {
            fn all() -> &'static [Self] {
                &[$(Self::$variant,)*]
            }

            fn image(self) -> EmbeddedKernelCubin {
                EmbeddedKernelCubin {
                    cubin: match self {
                        $(Self::$variant => {
                            include_bytes!(concat!(env!("OUT_DIR"), "/", $kernel_name, ".cubin"))
                        })*
                    },
                    function_name: match self {
                        $(Self::$variant => kernel_function_name!($kernel_name),)*
                    },
                    dynamic_shared_memory: self.dynamic_shared_memory(),
                }
            }

            fn ordinal(self) -> usize {
                self as usize
            }
        }
    };
}

routed_experts_kernel_family!([
    CombineExpertOutputs => "combine_expert_outputs",
    GroupExpertAssignments => "group_expert_assignments",
    GroupExpertAssignmentsCountBlocks => "group_expert_assignments_count_blocks",
    GroupExpertAssignmentsScanBlocks => "group_expert_assignments_scan_blocks",
    GroupExpertAssignmentsScatterBlocks => "group_expert_assignments_scatter_blocks",
    Nvfp4ExpertGateUpSwigluQuantizeSmallM => "nvfp4_expert_gate_up_swiglu_quantize_small_m",
    Nvfp4ExpertLinearMmaTiles => "nvfp4_expert_linear_mma_tiles",
    Nvfp4ExpertLinearMmaTilesGatheringTokenRows => "nvfp4_expert_linear_mma_tiles_gathering_token_rows",
    Nvfp4ExpertLinearMmaTilesGatheringTokenRowsStagedByTma => "nvfp4_expert_linear_mma_tiles_gathering_token_rows_staged_by_tma",
    Nvfp4ExpertLinearMmaTilesStagedByTma => "nvfp4_expert_linear_mma_tiles_staged_by_tma",
    RouteTokens => "route_tokens",
    SwigluAndQuantizeNvfp4GroupedRows => "swiglu_and_quantize_nvfp4_grouped_rows",
]);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RoutedExpertsKernel {
    CombineExpertOutputs,
    GroupExpertAssignments,
    GroupExpertAssignmentsCountBlocks,
    GroupExpertAssignmentsScanBlocks,
    GroupExpertAssignmentsScatterBlocks,
    Nvfp4ExpertGateUpSwigluQuantizeSmallM,
    Nvfp4ExpertLinearMmaTiles,
    Nvfp4ExpertLinearMmaTilesGatheringTokenRows,
    Nvfp4ExpertLinearMmaTilesGatheringTokenRowsStagedByTma,
    Nvfp4ExpertLinearMmaTilesStagedByTma,
    RouteTokens,
    SwigluAndQuantizeNvfp4GroupedRows,
}

impl RoutedExpertsKernel {
    const fn dynamic_shared_memory(self) -> DynamicSharedMemorySizing {
        match self {
            Self::Nvfp4ExpertLinearMmaTilesGatheringTokenRowsStagedByTma
            | Self::Nvfp4ExpertLinearMmaTilesStagedByTma => {
                DynamicSharedMemorySizing::ReadFromModuleSymbol
            }
            Self::CombineExpertOutputs
            | Self::GroupExpertAssignments
            | Self::GroupExpertAssignmentsCountBlocks
            | Self::GroupExpertAssignmentsScanBlocks
            | Self::GroupExpertAssignmentsScatterBlocks
            | Self::Nvfp4ExpertGateUpSwigluQuantizeSmallM
            | Self::Nvfp4ExpertLinearMmaTiles
            | Self::Nvfp4ExpertLinearMmaTilesGatheringTokenRows
            | Self::RouteTokens
            | Self::SwigluAndQuantizeNvfp4GroupedRows => DynamicSharedMemorySizing::Unused,
        }
    }
}

#[cfg(test)]
mod tests {
    use mist_cuda_cubin_kernel_launcher::cuda_kernel_family::CudaKernelFamily;

    use super::RoutedExpertsKernel;

    #[test]
    fn every_kernel_sits_at_its_ordinal_in_the_kernel_list() {
        assert!(
            RoutedExpertsKernel::all()
                .iter()
                .enumerate()
                .all(|(index, kernel)| kernel.ordinal() == index)
        );
    }
}
