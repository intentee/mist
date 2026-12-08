use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_gptq::cuda_gptq_error::CudaGptqError;
use mist_cuda_gptq::cuda_gptq_workspace::CudaGptqWorkspace;
use mist_cuda_gptq::cuda_gptq_workspace_size::CudaGptqWorkspaceSize;
use mist_gptq::act_order_column_major_weights::ActOrderColumnMajorWeights;
use mist_gptq::gptq_problem::GptqProblem;
use mist_weight_quantization_grid::weight_quantization_grid::WeightQuantizationGrid;

/// # Errors
///
/// Returns the [`CudaGptqError`] of a workspace the device cannot reserve or release, or of a problem it cannot quantize.
pub fn device_gptq_codes(
    device: &CudaDevice,
    capacity: CudaGptqWorkspaceSize,
    problem: &GptqProblem,
    act_order_column_major_weights: &ActOrderColumnMajorWeights,
    grid: &WeightQuantizationGrid<'_>,
) -> Result<Vec<u8>, CudaGptqError> {
    CudaGptqWorkspace::reserve(device, capacity).and_then(|mut workspace| {
        let codes = workspace
            .factored(device, problem)
            .and_then(|factored| factored.quantized_codes(act_order_column_major_weights, grid));

        workspace.released(device).and(codes)
    })
}
