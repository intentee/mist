use std::num::NonZeroU32;

use mist_cuda_dense_projection_kernels::dense_projection_kernel::DenseProjectionKernel;
use mist_cuda_dense_projection_kernels::dense_projection_kernels::DenseProjectionKernels;
use mist_cuda_dense_projection_kernels::dense_projection_kernels_error::DenseProjectionKernelsError;
use mist_cuda_dense_projection_kernels::linear_rows::LinearRows;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_projection_tile_shapes::projection_tile_shapes_error::ProjectionTileShapesError;

#[test]
fn linear_rows_output_column_blocks_past_the_grid_limit_are_rejected() {
    let device = CudaDevice::open(0).unwrap();
    let kernels = DenseProjectionKernels::load(&device).unwrap();
    let allocation = device.allocate_memory(2).unwrap();

    assert!(matches!(
        kernels.linear_rows(
            &device,
            LinearRows {
                input_rows: *allocation,
                weight: *allocation,
                row_count: NonZeroU32::MIN,
                input_column_count: NonZeroU32::MIN,
                output_column_count: NonZeroU32::new(65_535 * 16 + 1).unwrap(),
                output_rows: *allocation,
            }
        ),
        Err(DenseProjectionKernelsError::LaunchOutsideTileShapes(
            ProjectionTileShapesError::OutputColumnBlocksPastGridLimit {
                kernel: DenseProjectionKernel::LinearMmaShortTiles,
                output_column_block_count: 65_536,
                max_grid_block_count_y: 65_535
            }
        ))
    ));
}
