use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernels::add_rms_norm_rows::AddRmsNormRows;
use mist_cuda_kernels::cuda_kernel::CudaKernel;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::cuda_kernels_error::CudaKernelsError;

#[test]
fn add_rms_norm_rows_whose_column_count_is_not_whole_vectors_are_rejected() {
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
    let allocation = kernels.device().allocate_memory(64).unwrap();

    assert!(matches!(
        kernels.add_rms_norm_rows(AddRmsNormRows {
            residual_rows: *allocation,
            branch_rows: *allocation,
            sum_rows: *allocation,
            scale: *allocation,
            epsilon: 1e-6,
            token_count: NonZeroU32::MIN,
            column_count: NonZeroU32::new(12).unwrap(),
            normalized_rows: *allocation,
        }),
        Err(CudaKernelsError::RmsNormColumnCountNotWholeVectors {
            kernel: CudaKernel::AddRmsNormRows,
            column_count: 12,
            columns_per_vector: 8,
        })
    ));
}
