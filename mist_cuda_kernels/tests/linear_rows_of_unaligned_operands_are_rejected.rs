use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernels::cuda_kernel::CudaKernel;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::cuda_kernels_error::CudaKernelsError;
use mist_cuda_kernels::linear_rows::LinearRows;

#[test]
fn linear_rows_of_unaligned_operands_are_rejected() {
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
    let allocation = kernels.device().allocate_memory(2).unwrap();

    assert!(matches!(
        kernels.linear_rows(LinearRows {
            input_rows: *allocation,
            weight: *allocation,
            row_count: NonZeroU32::MIN,
            input_column_count: NonZeroU32::MIN,
            output_column_count: NonZeroU32::MIN,
            output_rows: *allocation,
        }),
        Err(CudaKernelsError::MmaOperandsNotVectorAligned {
            kernel: CudaKernel::LinearMmaShortTiles
        })
    ));
}
