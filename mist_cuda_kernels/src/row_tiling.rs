use std::ffi::c_uint;
use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::constants::PROJECTION_TILE;
use crate::projection_kernel::ProjectionKernel;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RowTiling {
    Available { column_block_count: c_uint },
    Unavailable,
}

impl RowTiling {
    pub(crate) fn of_projection_operands(
        input_rows: CudaDeviceRegion,
        weight: CudaDeviceRegion,
        input_column_count: NonZeroU32,
        output_column_count: NonZeroU32,
        ProjectionKernel {
            input_element_bytes,
            weight_element_bytes,
            ..
        }: ProjectionKernel,
    ) -> Self {
        if PROJECTION_TILE.admits_vector_loads(input_rows, input_column_count, input_element_bytes)
            && PROJECTION_TILE.admits_vector_loads(weight, input_column_count, weight_element_bytes)
        {
            Self::Available {
                column_block_count: output_column_count
                    .get()
                    .div_ceil(PROJECTION_TILE.columns()),
            }
        } else {
            Self::Unavailable
        }
    }
}
