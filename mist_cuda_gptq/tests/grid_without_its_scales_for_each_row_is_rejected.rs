use std::num::NonZeroU32;
use std::num::NonZeroUsize;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_gptq::cuda_gptq_error::CudaGptqError;
use mist_cuda_gptq::cuda_gptq_solver::CudaGptqSolver;
use mist_cuda_gptq::cuda_gptq_solver_capacity::CudaGptqSolverCapacity;
use mist_gptq_hessian_conditioning::gptq_problem::GptqProblem;
use mist_weight_quantization_grid::weight_element_format::WeightElementFormat;
use mist_weight_quantization_grid::weight_quantization_grid::WeightQuantizationGrid;
use mist_weight_quantization_grid::weight_rows::WeightRows;

#[test]
fn grid_without_its_scales_for_each_row_is_rejected() {
    let problem = GptqProblem::of_upper_triangle_of_square_hessian(
        &[1.0, 0.0, 0.0, 1.0],
        NonZeroUsize::new(2).unwrap(),
    )
    .unwrap();
    let device = CudaDevice::open(0).unwrap();
    let mut solver = CudaGptqSolver::reserve(
        &device,
        CudaGptqSolverCapacity {
            hessian_columns: NonZeroU32::new(2).unwrap(),
            tensor_weight_count: NonZeroUsize::new(4).unwrap(),
            tensor_group_scale_count: NonZeroUsize::new(2).unwrap(),
        },
    )
    .unwrap();
    let codes = solver
        .factored_hessian(&device, &problem)
        .and_then(|factored| {
            factored.quantized_codes(
                &problem
                    .act_order_column_major_weights(
                        &WeightRows::of_whole_rows(vec![1.0; 4], NonZeroUsize::new(2).unwrap())
                            .unwrap(),
                    )
                    .unwrap(),
                &WeightQuantizationGrid {
                    group_scales: &[1.0],
                    scales_per_row: NonZeroUsize::MIN,
                    columns_per_scale: NonZeroUsize::new(2).unwrap(),
                    element_format: WeightElementFormat::Fp8E4m3,
                },
            )
        });

    solver.released(&device).unwrap();

    assert!(matches!(
        codes,
        Err(CudaGptqError::GroupScaleCountNotScalesPerRowTimesRows {
            group_scale_count: 1,
            row_count: 2,
            scales_per_row: 1
        })
    ));
}
