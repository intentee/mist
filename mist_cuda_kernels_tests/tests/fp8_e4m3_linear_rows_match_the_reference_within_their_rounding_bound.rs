use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels_tests::fp8_e4m3_linear_rows_case::Fp8E4m3LinearRowsCase;
use mist_cuda_kernels_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernels_tests::rounding_error_bound::RoundingErrorBound;

#[test]
fn fp8_e4m3_linear_rows_match_the_reference_within_their_rounding_bound() {
    let input_column_count: u32 = 1500;
    let case = Fp8E4m3LinearRowsCase::seeded(
        NonZeroU32::new(5).unwrap(),
        NonZeroU32::new(input_column_count).unwrap(),
        NonZeroU32::new(1100).unwrap(),
    )
    .unwrap();
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
    let bound = RoundingErrorBound {
        rounded_operation_count: input_column_count + 2,
    };
    let kernel_output_rows = case
        .kernel_output_rows(
            KernelCaseDeviceMemory {
                device: kernels.device(),
            },
            &kernels,
        )
        .unwrap();
    let reference_output_rows = case.reference_output_rows().unwrap();
    let sums_of_absolute_products = case.sums_of_absolute_products().unwrap();

    assert_eq!(
        kernel_output_rows
            .iter()
            .zip(&reference_output_rows)
            .zip(&sums_of_absolute_products)
            .enumerate()
            .filter(
                |(_, ((device_value, reference_value), sum_of_absolute_products))| {
                    (*device_value - *reference_value).abs()
                        > bound.bf16_dot_product_absolute_tolerance(
                            **reference_value,
                            **sum_of_absolute_products,
                        )
                }
            )
            .map(|(index, _)| index)
            .collect::<Vec<usize>>(),
        Vec::<usize>::new()
    );
}
