use std::num::NonZeroU32;
use std::num::NonZeroUsize;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_gptq::cuda_gptq_workspace_size::CudaGptqWorkspaceSize;
use mist_cuda_gptq_tests::device_gptq_codes::device_gptq_codes;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_decoder_layout::nvfp4_weight_global_scale_form::Nvfp4WeightGlobalScaleForm;
use mist_gptq::gptq_problem::GptqProblem;
use mist_gptq_reference::correlated_gptq_case::CorrelatedGptqCase;
use mist_gptq_reference::reference_gptq_codes::reference_gptq_codes;
use mist_nvfp4_block_weight_scales::nvfp4_block_weight_scales::Nvfp4BlockWeightScales;
use mist_weight_quantization_grid::weight_rows::WeightRows;

#[test]
fn device_gptq_codes_equal_the_reference_for_nvfp4_block_scales_in_a_larger_workspace() {
    let case = CorrelatedGptqCase::generated(31, 24, NonZeroUsize::new(320).unwrap(), 400);
    let problem =
        GptqProblem::of_upper_triangle_of_square_hessian(&case.hessian, case.column_count).unwrap();
    let rows = WeightRows::of_whole_rows(case.weights.clone(), case.column_count).unwrap();
    let weights = problem.act_order_column_major_weights(&rows).unwrap();
    let scales =
        Nvfp4BlockWeightScales::of_rows(&rows, Nvfp4WeightGlobalScaleForm::F32OneElement).unwrap();
    let grid = scales.grid();
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
    let codes = device_gptq_codes(
        &kernels,
        CudaGptqWorkspaceSize {
            hessian_columns: NonZeroU32::new(384).unwrap(),
            tensor_weight_count: NonZeroUsize::new(2 * weights.values().len()).unwrap(),
            tensor_group_scale_count: NonZeroUsize::new(2 * grid.group_scales.len()).unwrap(),
        },
        &problem,
        &weights,
        &grid,
    );

    kernels.unload().unwrap();

    assert_eq!(
        codes.unwrap(),
        reference_gptq_codes(&problem, &weights, &grid).unwrap()
    );
}
