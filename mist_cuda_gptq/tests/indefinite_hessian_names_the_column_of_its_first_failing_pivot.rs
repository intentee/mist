use std::num::NonZeroU32;
use std::num::NonZeroUsize;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_gptq::cuda_gptq_error::CudaGptqError;
use mist_cuda_gptq::cuda_gptq_solver::CudaGptqSolver;
use mist_cuda_gptq::cuda_gptq_solver_capacity::CudaGptqSolverCapacity;
use mist_gptq_hessian_conditioning::gptq_problem::GptqProblem;

#[test]
fn indefinite_hessian_names_the_column_of_its_first_failing_pivot() {
    let problem = GptqProblem::of_upper_triangle_of_square_hessian(
        &[1.0, 2.0, 2.0, 1.0],
        NonZeroUsize::new(2).unwrap(),
    )
    .unwrap();
    let device = CudaDevice::open(0).unwrap();
    let mut solver = CudaGptqSolver::reserve(
        &device,
        CudaGptqSolverCapacity {
            hessian_columns: NonZeroU32::new(2).unwrap(),
            tensor_weight_count: NonZeroUsize::new(2).unwrap(),
            tensor_group_scale_count: NonZeroUsize::MIN,
        },
    )
    .unwrap();
    let factored = solver.factored_hessian(&device, &problem).map(drop);

    solver.released(&device).unwrap();

    assert!(matches!(
        factored,
        Err(CudaGptqError::HessianNotPositiveDefinite { column: 0 })
    ));
}
