use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernel_families_tests::kernel_families_tests_error::KernelFamiliesTestsError;
use mist_cuda_kernel_families_tests::linear_rows_case::LinearRowsCase;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_dtype_f32::f32_dtype::F32Dtype;

#[test]
fn f32_weight_logit_row_tiles_output_is_identical_to_each_row_projected_alone() {
    let case = LinearRowsCase::spanning_row_tiles(&Bf16Dtype, &F32Dtype).unwrap();
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let case_device_memory = KernelCaseDeviceMemory {
        device: kernels.device(),
    };
    let rows_in_tiles = case
        .kernel_output_rows(case_device_memory, &F32Dtype, |linear_rows| {
            kernels
                .dense_projection()
                .f32_weight_logit_rows(kernels.device(), linear_rows)
                .map_err(KernelFamiliesTestsError::DenseProjectionKernelNotRun)
        })
        .unwrap();
    let each_row_alone = case
        .each_row_alone()
        .unwrap()
        .iter()
        .flat_map(|row_case| {
            row_case
                .kernel_output_rows(case_device_memory, &F32Dtype, |linear_rows| {
                    kernels
                        .dense_projection()
                        .f32_weight_logit_rows(kernels.device(), linear_rows)
                        .map_err(KernelFamiliesTestsError::DenseProjectionKernelNotRun)
                })
                .unwrap()
        })
        .collect::<Vec<f64>>();

    assert_eq!(
        rows_in_tiles
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<u64>>(),
        each_row_alone
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<u64>>()
    );
}
