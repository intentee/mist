use std::num::NonZeroU32;

use mist_cuda_dense_projection_kernels::dense_projection_kernel::DenseProjectionKernel;
use mist_cuda_dense_projection_kernels::dense_projection_kernels::DenseProjectionKernels;
use mist_cuda_dense_projection_kernels::dense_projection_kernels_error::DenseProjectionKernelsError;
use mist_cuda_dense_projection_kernels::linear_rows::LinearRows;
use mist_cuda_driver_api::cuda_device::CudaDevice;

#[test]
fn linear_rows_of_unaligned_operands_are_rejected() {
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
                output_column_count: NonZeroU32::MIN,
                output_rows: *allocation,
            }
        ),
        Err(DenseProjectionKernelsError::MmaOperandsNotVectorAligned {
            kernel: DenseProjectionKernel::LinearMmaShortTiles
        })
    ));
}
