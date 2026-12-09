use std::num::NonZeroU32;
use std::num::NonZeroUsize;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_gptq::cuda_gptq_solver_capacity::CudaGptqSolverCapacity;
use mist_cuda_gptq_tests::device_gptq_codes::device_gptq_codes;
use mist_fp8_e4m3_channel_scales::fp8_e4m3_channel_scales::Fp8E4m3ChannelScales;
use mist_gptq_hessian_conditioning::gptq_problem::GptqProblem;
use mist_gptq_reference::correlated_gptq_case::CorrelatedGptqCase;
use mist_gptq_reference::reference_gptq_codes::reference_gptq_codes;
use mist_weight_quantization_grid::weight_rows::WeightRows;

#[test]
fn device_gptq_codes_equal_the_reference_for_fp8_e4m3_channel_scales() {
    let case = CorrelatedGptqCase::generated(29, 24, NonZeroUsize::new(320).unwrap(), 400);
    let problem =
        GptqProblem::of_upper_triangle_of_square_hessian(&case.hessian, case.column_count).unwrap();
    let rows = WeightRows::of_whole_rows(case.weights.clone(), case.column_count).unwrap();
    let weights = problem.act_order_column_major_weights(&rows).unwrap();
    let scales = Fp8E4m3ChannelScales::of_rows(&rows);
    let grid = scales.grid();
    let device = CudaDevice::open(0).unwrap();
    let codes = device_gptq_codes(
        &device,
        CudaGptqSolverCapacity {
            hessian_columns: NonZeroU32::new(320).unwrap(),
            tensor_weight_count: NonZeroUsize::new(weights.values().len()).unwrap(),
            tensor_group_scale_count: NonZeroUsize::new(grid.group_scales.len()).unwrap(),
        },
        &problem,
        &weights,
        &grid,
    );

    assert_eq!(
        codes.unwrap(),
        reference_gptq_codes(&problem, &weights, &grid).unwrap()
    );
}
