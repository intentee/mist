use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::add_rms_norm_rows_case::AddRmsNormRowsCase;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernel_families_tests::rounding_error_bound::RoundingErrorBound;

#[test]
fn add_rms_norm_rows_sums_match_the_reference_within_their_rounding_bound() {
    let case =
        AddRmsNormRowsCase::seeded(NonZeroU32::new(3).unwrap(), NonZeroU32::new(1496).unwrap())
            .unwrap();
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let tolerance = RoundingErrorBound {
        rounded_operation_count: 1,
    }
    .bf16_result_relative_tolerance();
    let [residual, branch] = case.bf16_operands().unwrap();
    let output = case
        .kernel_output(
            KernelCaseDeviceMemory {
                device: kernels.device(),
            },
            &kernels,
        )
        .unwrap();

    assert_eq!(
        output
            .sum_rows
            .iter()
            .zip(residual.iter().zip(&branch))
            .enumerate()
            .filter(|(_, (kernel_value, (residual, branch)))| {
                let reference_value = *residual + *branch;

                (f64::from(**kernel_value) - reference_value).abs()
                    > tolerance * reference_value.abs()
            })
            .map(|(index, _)| index)
            .collect::<Vec<usize>>(),
        Vec::<usize>::new()
    );
}
