use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_normalization_kernels::add_rms_norm_rows::AddRmsNormRows;
use mist_cuda_normalization_kernels::normalization_kernel::NormalizationKernel;
use mist_cuda_normalization_kernels::normalization_kernels::NormalizationKernels;
use mist_cuda_normalization_kernels::normalization_kernels_error::NormalizationKernelsError;

#[test]
fn add_rms_norm_rows_wider_than_a_block_holds_are_rejected() {
    let device = CudaDevice::open(0).unwrap();
    let kernels = NormalizationKernels::load(&device).unwrap();
    let allocation = device.allocate_memory(2).unwrap();

    assert!(matches!(
        kernels.add_rms_norm_rows(
            &device,
            AddRmsNormRows {
                residual_rows: *allocation,
                branch_rows: *allocation,
                sum_rows: *allocation,
                scale: *allocation,
                epsilon: 1e-6,
                token_count: NonZeroU32::MIN,
                column_count: NonZeroU32::new(8_200).unwrap(),
                normalized_rows: *allocation,
            }
        ),
        Err(NormalizationKernelsError::RmsNormColumnsPastBlockCapacity {
            kernel: NormalizationKernel::AddRmsNorm,
            column_count: 8_200,
            max_column_count: 8_192,
        })
    ));
}
