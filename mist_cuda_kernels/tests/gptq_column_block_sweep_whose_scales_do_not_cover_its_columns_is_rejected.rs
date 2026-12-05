use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::cuda_kernels_error::CudaKernelsError;
use mist_cuda_kernels::sweep_gptq_column_block::SweepGptqColumnBlock;
use mist_weight_quantization_grid::weight_element_format::WeightElementFormat;

#[test]
fn gptq_column_block_sweep_whose_scales_do_not_cover_its_columns_is_rejected() {
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
    let allocation = *kernels.device().allocate_memory(4).unwrap();

    assert!(matches!(
        kernels.sweep_gptq_column_block(SweepGptqColumnBlock {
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
        }),
        Err(
            CudaKernelsError::SweepGptqColumnBlockScalesNotCoveringColumns {
                column_count: 32,
                scales_per_row: 1,
                columns_per_scale: 16,
            }
        )
    ));
}
