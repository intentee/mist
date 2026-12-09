use std::num::NonZeroU32;

use mist_cuda_cubin_kernel_launcher::row_tiling::RowTiling;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::constants::PROJECTION_TILE;
use crate::projection_kernel::ProjectionKernel;

pub struct ProjectionOperandAlignment {
    pub input_rows: CudaDeviceRegion,
    pub weight: CudaDeviceRegion,
    pub input_column_count: NonZeroU32,
    pub output_column_count: NonZeroU32,
}

impl ProjectionOperandAlignment {
    pub(crate) fn row_tiling(
        self,
        ProjectionKernel {
            input_element_bytes,
            weight_element_bytes,
            ..
        }: ProjectionKernel,
    ) -> RowTiling {
        let Self {
            input_rows,
            weight,
            input_column_count,
            output_column_count,
        } = self;

        if PROJECTION_TILE.admits_vector_loads(input_rows, input_column_count, input_element_bytes)
            && PROJECTION_TILE.admits_vector_loads(weight, input_column_count, weight_element_bytes)
        {
            RowTiling::Available {
                column_block_count: output_column_count
                    .get()
                    .div_ceil(PROJECTION_TILE.columns()),
            }
        } else {
            RowTiling::Unavailable
        }
    }
}
