use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_normalization_kernels::add_rms_norm_rows::AddRmsNormRows;
use mist_cuda_normalization_kernels::normalization_buffer_argument::NormalizationBufferArgument;
use mist_cuda_normalization_kernels::normalization_kernel::NormalizationKernel;
use mist_cuda_normalization_kernels::normalization_kernels::NormalizationKernels;
use mist_cuda_normalization_kernels::normalization_kernels_error::NormalizationKernelsError;

#[test]
fn add_rms_norm_rows_whose_residual_rows_are_not_vector_aligned_are_rejected() {
    let device = CudaDevice::open(0).unwrap();
    let kernels = NormalizationKernels::load(&device).unwrap();
    let allocation = device.allocate_memory(64).unwrap();

    assert!(matches!(
        kernels.add_rms_norm_rows(
            &device,
            AddRmsNormRows {
                residual_rows: allocation.sub_region(2, 16).unwrap(),
                branch_rows: *allocation,
                sum_rows: *allocation,
                scale: *allocation,
                epsilon: 1e-6,
                token_count: NonZeroU32::MIN,
                column_count: NonZeroU32::new(8).unwrap(),
                normalized_rows: *allocation,
            }
        ),
        Err(NormalizationKernelsError::RmsNormArgumentNotVectorAligned {
            kernel: NormalizationKernel::AddRmsNorm,
            argument: NormalizationBufferArgument::AddRmsNormRowsResidualRows,
            alignment_bytes: 16,
        })
    ));
}
