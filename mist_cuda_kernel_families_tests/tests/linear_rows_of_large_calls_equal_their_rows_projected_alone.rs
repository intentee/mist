use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernel_families_tests::kernel_families_tests_error::KernelFamiliesTestsError;
use mist_cuda_kernel_families_tests::linear_rows_case::LinearRowsCase;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;

#[test]
fn linear_rows_of_large_calls_equal_their_rows_projected_alone() {
    let input_column_count = 2048;
    let row_output_bytes = 2048 * size_of::<u16>();
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let case_device_memory = KernelCaseDeviceMemory {
        device: kernels.device(),
    };
    let case = LinearRowsCase::seeded(
        &Bf16Dtype,
        &Bf16Dtype,
        NonZeroU32::new(1024).unwrap(),
        NonZeroU32::new(input_column_count).unwrap(),
        NonZeroU32::new(2048).unwrap(),
    )
    .unwrap();
    let output_bytes_of = |case: &LinearRowsCase| {
        case.kernel_output_bytes(case_device_memory, &Bf16Dtype, |linear_rows| {
            kernels
                .dense_projection()
                .linear_rows(kernels.device(), linear_rows)
                .map_err(KernelFamiliesTestsError::DenseProjectionKernelNotRun)
        })
        .unwrap()
    };
    let rows_of_the_call = output_bytes_of(&case);
    let sampled_rows = [0, 517, 1023];
    let input_row_elements = usize::try_from(input_column_count).unwrap();

    assert_eq!(
        sampled_rows.map(|row: usize| {
            rows_of_the_call
                .get(row * row_output_bytes..(row + 1) * row_output_bytes)
                .unwrap()
                .to_vec()
        }),
        sampled_rows.map(|row| {
            output_bytes_of(&LinearRowsCase {
                input_rows: case
                    .input_rows
                    .get(row * input_row_elements..(row + 1) * input_row_elements)
                    .unwrap()
                    .to_vec(),
                row_count: NonZeroU32::MIN,
                ..case.clone()
            })
        })
    );
}
