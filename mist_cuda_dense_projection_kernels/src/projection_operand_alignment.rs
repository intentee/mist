use std::num::NonZeroU32;

use mist_cuda_cubin_kernel_launcher::row_tiling::RowTiling;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::row_buffer_sixteen_byte_access_check::RowBufferSixteenByteAccessCheck;
use mist_cuda_projection_tile_shapes::constants::PROJECTION_TILE;

use crate::dense_projection_kind::DenseProjectionKind;

pub struct ProjectionOperandAlignment {
    pub input_rows: CudaDeviceRegion,
    pub weight: CudaDeviceRegion,
    pub input_column_count: NonZeroU32,
    pub output_column_count: NonZeroU32,
}

impl ProjectionOperandAlignment {
    pub(crate) fn row_tiling(
        self,
        DenseProjectionKind {
            input_element_bytes,
            weight_element_bytes,
            ..
        }: DenseProjectionKind,
    ) -> RowTiling {
        let Self {
            input_rows,
            weight,
            input_column_count,
            output_column_count,
        } = self;

        let input_rows_check = RowBufferSixteenByteAccessCheck {
            rows: input_rows,
            row_element_count: input_column_count,
            element_byte_count: input_element_bytes,
        };
        let weight_check = RowBufferSixteenByteAccessCheck {
            rows: weight,
            row_element_count: input_column_count,
            element_byte_count: weight_element_bytes,
        };

        if input_rows_check.admits_sixteen_byte_access()
            && weight_check.admits_sixteen_byte_access()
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
