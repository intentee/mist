use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_gptq::cuda_gptq_error::CudaGptqError;
use mist_cuda_gptq::cuda_gptq_solver::CudaGptqSolver;
use mist_cuda_gptq::cuda_gptq_solver_capacity::CudaGptqSolverCapacity;
use mist_gptq_hessian_conditioning::act_order_column_major_weights::ActOrderColumnMajorWeights;
use mist_gptq_hessian_conditioning::gptq_problem::GptqProblem;
use mist_weight_quantization_grid::weight_quantization_grid::WeightQuantizationGrid;

/// # Errors
///
/// Returns the [`CudaGptqError`] of a solver the device cannot reserve or release, or of a problem it cannot quantize.
pub fn device_gptq_codes(
    device: &CudaDevice,
    capacity: CudaGptqSolverCapacity,
    problem: &GptqProblem,
    act_order_column_major_weights: &ActOrderColumnMajorWeights,
    grid: &WeightQuantizationGrid<'_>,
) -> Result<Vec<u8>, CudaGptqError> {
    CudaGptqSolver::reserve(device, capacity).and_then(|mut solver| {
        let codes = solver
            .factored_hessian(device, problem)
            .and_then(|factored| factored.quantized_codes(act_order_column_major_weights, grid));

        solver.released(device).and(codes)
    })
}
