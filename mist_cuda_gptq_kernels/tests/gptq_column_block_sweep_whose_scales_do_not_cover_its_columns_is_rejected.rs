use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_gptq_kernels::cuda_gptq_kernels::CudaGptqKernels;
use mist_cuda_gptq_kernels::cuda_gptq_kernels_error::CudaGptqKernelsError;
use mist_cuda_gptq_kernels::sweep_gptq_column_block::SweepGptqColumnBlock;
use mist_weight_quantization_grid::weight_element_format::WeightElementFormat;

#[test]
fn gptq_column_block_sweep_whose_scales_do_not_cover_its_columns_is_rejected() {
    let device = CudaDevice::open(0).unwrap();
    let kernels = CudaGptqKernels::load(&device).unwrap();
    let allocation = *device.allocate_memory(4).unwrap();

    assert!(matches!(
        kernels.sweep_gptq_column_block(
            &device,
            SweepGptqColumnBlock {
                hessian_upper_cholesky_factor: allocation,
                column_count: NonZeroU32::new(32).unwrap(),
                row_count: NonZeroU32::MIN,
                block_start: 0,
                block_end: NonZeroU32::new(32).unwrap(),
                unswept_weights_and_swept_errors: allocation,
                pending_updates: allocation,
                group_scales: allocation,
                scales_per_row: NonZeroU32::MIN,
                columns_per_scale: NonZeroU32::new(16).unwrap(),
                column_of_each_position: allocation,
                codes: allocation,
                element_format: WeightElementFormat::E2m1,
            }
        ),
        Err(
            CudaGptqKernelsError::SweepGptqColumnBlockScalesNotCoveringColumns {
                column_count: 32,
                scales_per_row: 1,
                columns_per_scale: 16,
            }
        )
    ));
}
