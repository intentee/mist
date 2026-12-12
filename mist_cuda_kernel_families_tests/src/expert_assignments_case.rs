use std::num::NonZeroU32;

use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_routed_experts_kernels::constants::MULTI_BLOCK_EXPERT_GROUPING_MAX_BLOCKS;
use mist_cuda_routed_experts_kernels::expert_routing::ExpertRouting;
use mist_cuda_routed_experts_kernels::group_expert_assignments::GroupExpertAssignments;

use crate::grouped_expert_assignments::GroupedExpertAssignments;
use crate::kernel_case_device_memory::KernelCaseDeviceMemory;
use crate::kernel_families_tests_error::KernelFamiliesTestsError;

#[derive(Clone, Debug)]
pub struct ExpertAssignmentsCase {
    pub token_count: NonZeroU32,
    pub routing: ExpertRouting,
    pub token_experts: Vec<u32>,
}

impl ExpertAssignmentsCase {
    #[must_use]
    pub fn cycling(token_count: NonZeroU32, routing: ExpertRouting) -> Self {
        let ExpertRouting {
            expert_count,
            experts_per_token,
        } = routing;

        Self {
            token_count,
            routing,
            token_experts: (0..token_count.get())
                .flat_map(|token| {
                    let mut experts: Vec<u32> = (0..experts_per_token.get())
                        .map(|rank| (token.saturating_mul(3).saturating_add(rank)) % expert_count)
                        .collect();

                    experts.sort_unstable();

                    experts
                })
                .collect(),
        }
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of device memory that cannot be allocated or written, or of a kernel that does not run.
    pub fn kernel_grouped_assignments(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        kernels: &KernelFamilies,
    ) -> Result<GroupedExpertAssignments, KernelFamiliesTestsError> {
        let assignment_bytes = self.token_experts.len().saturating_mul(size_of::<u32>());
        let tile_bytes = usize::try_from(self.routing.expert_count.get())
            .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)?
            .saturating_mul(size_of::<u32>())
            .saturating_add(assignment_bytes);
        let token_experts = case_device_memory.uploaded(
            &self
                .token_experts
                .iter()
                .flat_map(|expert| expert.to_le_bytes())
                .collect::<Vec<u8>>(),
        )?;
        let grouped = GroupedExpertAssignments {
            grouped_row_token_indices: case_device_memory.allocated(assignment_bytes)?,
            assignment_grouped_row_indices: case_device_memory.allocated(assignment_bytes)?,
            tile_experts: case_device_memory.allocated(tile_bytes)?,
            tile_first_rows: case_device_memory.allocated(tile_bytes)?,
            tile_row_counts: case_device_memory.allocated(tile_bytes)?,
            tile_count: case_device_memory.allocated(size_of::<u32>())?,
        };

        let block_histogram_bytes = usize::try_from(
            MULTI_BLOCK_EXPERT_GROUPING_MAX_BLOCKS.saturating_mul(self.routing.expert_count.get()),
        )
        .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)?
        .saturating_mul(size_of::<u32>());
        let block_histograms = case_device_memory.allocated(block_histogram_bytes)?;

        kernels
            .routed_experts()
            .group_expert_assignments(
                kernels.device(),
                GroupExpertAssignments {
                    token_experts: *token_experts,
                    routing: self.routing,
                    token_count: self.token_count,
                    grouped_row_token_indices: *grouped.grouped_row_token_indices,
                    assignment_grouped_row_indices: *grouped.assignment_grouped_row_indices,
                    block_histograms: *block_histograms,
                    expert_tiles: grouped.expert_tiles(),
                },
            )
            .map_err(KernelFamiliesTestsError::RoutedExpertsKernelNotRun)
            .map(|()| grouped)
    }

    #[must_use]
    pub fn reference_assignment_grouped_row_indices(&self) -> Vec<u32> {
        let mut assignment_rows: Vec<[u32; 2]> = self
            .reference_grouped_assignments()
            .into_iter()
            .zip(0_u32..)
            .map(<[u32; 2]>::from)
            .collect();

        assignment_rows.sort_unstable();

        assignment_rows.into_iter().map(|[_, row]| row).collect()
    }

    #[must_use]
    pub fn reference_grouped_experts(&self) -> Vec<u32> {
        (0..self.routing.expert_count.get())
            .flat_map(|expert| {
                self.token_experts
                    .iter()
                    .filter(move |&&token_expert| token_expert == expert)
                    .map(move |_| expert)
            })
            .collect()
    }

    #[must_use]
    pub fn reference_grouped_row_token_indices(&self) -> Vec<u32> {
        self.reference_grouped_assignments()
            .into_iter()
            .map(|assignment| assignment / self.routing.experts_per_token)
            .collect()
    }

    fn reference_grouped_assignments(&self) -> Vec<u32> {
        (0..self.routing.expert_count.get())
            .flat_map(|expert| {
                self.token_experts
                    .iter()
                    .zip(0_u32..)
                    .filter(move |&(&token_expert, _)| token_expert == expert)
                    .map(|(_, assignment)| assignment)
            })
            .collect()
    }
}
