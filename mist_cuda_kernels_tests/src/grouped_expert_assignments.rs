use mist_cuda_driver_api::cuda_device_allocation::CudaDeviceAllocation;
use mist_cuda_routed_experts_kernels::expert_tiles::ExpertTiles;

pub struct GroupedExpertAssignments {
    pub grouped_row_token_indices: CudaDeviceAllocation,
    pub assignment_grouped_row_indices: CudaDeviceAllocation,
    pub tile_experts: CudaDeviceAllocation,
    pub tile_first_rows: CudaDeviceAllocation,
    pub tile_row_counts: CudaDeviceAllocation,
    pub tile_count: CudaDeviceAllocation,
}

impl GroupedExpertAssignments {
    #[must_use]
    pub fn expert_tiles(&self) -> ExpertTiles {
        ExpertTiles {
            experts: *self.tile_experts,
            first_rows: *self.tile_first_rows,
            row_counts: *self.tile_row_counts,
            count: *self.tile_count,
        }
    }
}
