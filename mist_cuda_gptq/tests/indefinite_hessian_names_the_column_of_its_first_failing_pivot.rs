use std::num::NonZeroU32;
use std::num::NonZeroUsize;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_gptq::cuda_gptq_error::CudaGptqError;
use mist_cuda_gptq::cuda_gptq_workspace::CudaGptqWorkspace;
use mist_cuda_gptq::cuda_gptq_workspace_size::CudaGptqWorkspaceSize;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_gptq::gptq_problem::GptqProblem;

#[test]
fn indefinite_hessian_names_the_column_of_its_first_failing_pivot() {
    let problem = GptqProblem::of_upper_triangle_of_square_hessian(
        &[1.0, 2.0, 2.0, 1.0],
        NonZeroUsize::new(2).unwrap(),
    )
    .unwrap();
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
    let mut workspace = CudaGptqWorkspace::reserve(
        kernels.device(),
        CudaGptqWorkspaceSize {
            hessian_columns: NonZeroU32::new(2).unwrap(),
            tensor_weight_count: NonZeroUsize::new(2).unwrap(),
            tensor_group_scale_count: NonZeroUsize::MIN,
        },
    )
    .unwrap();
    let factored = workspace.factored(&kernels, &problem).map(drop);

    workspace.released(kernels.device()).unwrap();
    kernels.unload().unwrap();

    assert!(matches!(
        factored,
        Err(CudaGptqError::HessianNotPositiveDefinite { column: 0 })
    ));
}
