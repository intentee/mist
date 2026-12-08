use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_gptq_kernels::accumulate_gptq_block_errors_into_pending_updates::AccumulateGptqBlockErrorsIntoPendingUpdates;
use mist_cuda_gptq_kernels::cuda_gptq_kernels::CudaGptqKernels;
use mist_cuda_gptq_kernels::cuda_gptq_kernels_error::CudaGptqKernelsError;

#[test]
fn gptq_pending_updates_of_a_block_past_the_columns_are_rejected() {
    let device = CudaDevice::open(0).unwrap();
    let kernels = CudaGptqKernels::load(&device).unwrap();
    let allocation = *device.allocate_memory(4).unwrap();

    assert!(matches!(
        kernels.accumulate_gptq_block_errors_into_pending_updates(
            &device,
            AccumulateGptqBlockErrorsIntoPendingUpdates {
                hessian_upper_cholesky_factor: allocation,
                column_count: NonZeroU32::new(32).unwrap(),
                row_count: NonZeroU32::MIN,
                block_start: NonZeroU32::new(16).unwrap(),
                block_end: NonZeroU32::new(33).unwrap(),
                unswept_weights_and_swept_errors: allocation,
                pending_updates: allocation,
            }
        ),
        Err(
            CudaGptqKernelsError::AccumulateGptqBlockErrorsIntoPendingUpdatesBlockOutsideColumns {
                block_start: 16,
                block_end: 33,
                column_count: 32,
            }
        )
    ));
}
