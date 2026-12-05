use mist_cuda_gptq::cuda_gptq_error::CudaGptqError;
use mist_cuda_gptq::cuda_gptq_workspace::CudaGptqWorkspace;
use mist_cuda_gptq::cuda_gptq_workspace_size::CudaGptqWorkspaceSize;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_gptq::gptq_problem::GptqProblem;
use mist_gptq::position_major_weights::PositionMajorWeights;
use mist_weight_quantization_grid::weight_quantization_grid::WeightQuantizationGrid;

/// # Errors
///
/// Returns the [`CudaGptqError`] of a workspace the device cannot reserve or release, or of a problem it cannot quantize.
pub fn device_gptq_codes(
    kernels: &CudaKernels,
    capacity: CudaGptqWorkspaceSize,
    problem: &GptqProblem,
    position_major_weights: &PositionMajorWeights,
    grid: &WeightQuantizationGrid<'_>,
) -> Result<Vec<u8>, CudaGptqError> {
    CudaGptqWorkspace::reserve(kernels.device(), capacity).and_then(|mut workspace| {
        let codes = workspace
            .factored(kernels, problem)
            .and_then(|factored| factored.quantized_codes(position_major_weights, grid));

        workspace.released(kernels.device()).and(codes)
    })
}
