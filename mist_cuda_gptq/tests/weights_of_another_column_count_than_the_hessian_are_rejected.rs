use std::num::NonZeroU32;
use std::num::NonZeroUsize;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_gptq::cuda_gptq_error::CudaGptqError;
use mist_cuda_gptq::cuda_gptq_workspace::CudaGptqWorkspace;
use mist_cuda_gptq::cuda_gptq_workspace_size::CudaGptqWorkspaceSize;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_gptq::gptq_problem::GptqProblem;
use mist_weight_quantization_grid::weight_element_format::WeightElementFormat;
use mist_weight_quantization_grid::weight_quantization_grid::WeightQuantizationGrid;
use mist_weight_quantization_grid::weight_rows::WeightRows;

#[test]
fn weights_of_another_column_count_than_the_hessian_are_rejected() {
    let problem = GptqProblem::of_upper_triangle_of_square_hessian(
        &[1.0, 0.0, 0.0, 1.0],
        NonZeroUsize::new(2).unwrap(),
    )
    .unwrap();
    let one_column_weights =
        GptqProblem::of_upper_triangle_of_square_hessian(&[1.0], NonZeroUsize::MIN)
            .unwrap()
            .act_order_column_major_weights(
                &WeightRows::of_whole_rows(vec![1.0; 2], NonZeroUsize::MIN).unwrap(),
            )
            .unwrap();
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
    let mut workspace = CudaGptqWorkspace::reserve(
        kernels.device(),
        CudaGptqWorkspaceSize {
            hessian_columns: NonZeroU32::new(2).unwrap(),
            tensor_weight_count: NonZeroUsize::new(4).unwrap(),
            tensor_group_scale_count: NonZeroUsize::new(2).unwrap(),
        },
    )
    .unwrap();
    let codes = workspace.factored(&kernels, &problem).and_then(|factored| {
        factored.quantized_codes(
            &one_column_weights,
            &WeightQuantizationGrid {
                group_scales: &[1.0, 1.0],
                scales_per_row: NonZeroUsize::MIN,
                columns_per_scale: NonZeroUsize::new(2).unwrap(),
                element_format: WeightElementFormat::Fp8E4m3,
            },
        )
    });

    workspace.released(kernels.device()).unwrap();
    kernels.unload().unwrap();

    assert!(matches!(
        codes,
        Err(CudaGptqError::WeightColumnsDifferFromHessian {
            weight_column_count: 1,
            hessian_column_count: 2
        })
    ));
}
