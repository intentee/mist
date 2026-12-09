use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernels::add_rms_norm_rows::AddRmsNormRows;
use mist_cuda_kernels::cuda_kernel::CudaKernel;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::cuda_kernels_error::CudaKernelsError;
use mist_cuda_kernels::kernel_buffer_argument::KernelBufferArgument;

#[test]
fn add_rms_norm_rows_whose_residual_rows_are_not_vector_aligned_are_rejected() {
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
    let allocation = kernels.device().allocate_memory(64).unwrap();

    assert!(matches!(
        kernels.add_rms_norm_rows(AddRmsNormRows {
            residual_rows: allocation.sub_region(2, 16).unwrap(),
            branch_rows: *allocation,
            sum_rows: *allocation,
            scale: *allocation,
            epsilon: 1e-6,
            token_count: NonZeroU32::MIN,
            column_count: NonZeroU32::new(8).unwrap(),
            normalized_rows: *allocation,
        }),
        Err(CudaKernelsError::RmsNormArgumentNotVectorAligned {
            kernel: CudaKernel::AddRmsNormRows,
            argument: KernelBufferArgument::AddRmsNormRowsResidualRows,
            alignment_bytes: 16,
        })
    ));
}
