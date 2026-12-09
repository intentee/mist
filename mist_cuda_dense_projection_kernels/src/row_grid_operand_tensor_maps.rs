use std::ffi::c_uint;
use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_driver_api::cuda_tensor_map::CudaTensorMap;
use mist_cuda_driver_api::cuda_tensor_map_swizzle::CudaTensorMapSwizzle;
use mist_cuda_projection_tile_shapes::constants::PROJECTION_TILE;
use mist_cuda_projection_tile_shapes::mma_row_grid_tile::MmaRowGridTile;

use crate::dense_projection_kernels_error::DenseProjectionKernelsError;
use crate::tensor_map_box::TensorMapBox;
use crate::tensor_map_global_rows::TensorMapGlobalRows;
use crate::tensor_map_layout::TensorMapLayout;

#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RowGridOperandTensorMaps {
    pub inputs: CudaTensorMap,
    pub weights: CudaTensorMap,
}

impl RowGridOperandTensorMaps {
    pub(crate) fn of_operand_rows(
        inputs: CudaDeviceRegion,
        weights: CudaDeviceRegion,
        row_bytes: NonZeroU32,
        mut found_or_encoded_tensor_map: impl FnMut(
            TensorMapLayout,
        ) -> Result<
            CudaTensorMap,
            DenseProjectionKernelsError,
        >,
    ) -> Result<Self, DenseProjectionKernelsError> {
        let MmaRowGridTile { rows, columns, .. } =
            PROJECTION_TILE.mma_large_row_grid_tile_staged_by_tma;

        found_or_encoded_tensor_map(Self::layout_of(inputs, row_bytes, rows)).and_then(
            |input_tensor_map| {
                found_or_encoded_tensor_map(Self::layout_of(weights, row_bytes, columns)).map(
                    |weight_tensor_map| Self {
                        inputs: input_tensor_map,
                        weights: weight_tensor_map,
                    },
                )
            },
        )
    }

    const fn layout_of(
        region: CudaDeviceRegion,
        row_bytes: NonZeroU32,
        box_rows: c_uint,
    ) -> TensorMapLayout {
        TensorMapLayout {
            global: TensorMapGlobalRows { region, row_bytes },
            copied_box: TensorMapBox {
                row_bytes: PROJECTION_TILE.mma_row_grid_chunk_input_column_bytes,
                rows: box_rows,
                swizzle: CudaTensorMapSwizzle::Bytes128,
            },
        }
    }
}
