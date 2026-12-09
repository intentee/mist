use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernels::cuda_kernel::CudaKernel;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::cuda_kernels_error::CudaKernelsError;
use mist_cuda_kernels::linear_rows::LinearRows;
use mist_cuda_projection_tile_shapes::projection_tile_shapes_error::ProjectionTileShapesError;

#[test]
fn linear_rows_output_column_blocks_past_the_grid_limit_are_rejected() {
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
    let device = kernels.device();
    let allocation = device.allocate_memory(2).unwrap();

    assert!(matches!(
        kernels.linear_rows(LinearRows {
            input_rows: *allocation,
            weight: *allocation,
            row_count: NonZeroU32::MIN,
            input_column_count: NonZeroU32::MIN,
            output_column_count: NonZeroU32::new(65_535 * 16 + 1).unwrap(),
            output_rows: *allocation,
        }),
        Err(CudaKernelsError::ProjectionLaunchOutsideTileShapes(
            ProjectionTileShapesError::OutputColumnBlocksPastGridLimit {
                kernel: CudaKernel::LinearMmaShortTiles,
                output_column_block_count: 65_536,
                max_grid_block_count_y: 65_535
            }
        ))
    ));
}
