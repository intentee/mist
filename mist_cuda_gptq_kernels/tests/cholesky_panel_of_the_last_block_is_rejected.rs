use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_gptq_kernels::cholesky_block::CholeskyBlock;
use mist_cuda_gptq_kernels::cuda_gptq_kernels::CudaGptqKernels;
use mist_cuda_gptq_kernels::cuda_gptq_kernels_error::CudaGptqKernelsError;

#[test]
fn cholesky_panel_of_the_last_block_is_rejected() {
    let device = CudaDevice::open(0).unwrap();
    let kernels = CudaGptqKernels::load(&device).unwrap();
    let allocation = device.allocate_memory(16).unwrap();

    assert!(matches!(
        kernels.solve_cholesky_panel(
            &device,
            CholeskyBlock {
                matrix: *allocation,
                column_count: NonZeroU32::new(2).unwrap(),
                block_start: 0,
                block_end: NonZeroU32::new(2).unwrap(),
            }
        ),
        Err(CudaGptqKernelsError::CholeskyBlockWithoutTrailingColumns { block_end: 2 })
    ));
}
