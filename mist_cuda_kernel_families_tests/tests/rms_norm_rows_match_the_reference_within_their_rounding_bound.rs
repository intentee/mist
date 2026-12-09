use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernel_families_tests::rms_norm_rows_case::RmsNormRowsCase;
use mist_cuda_kernel_families_tests::rounding_error_bound::RoundingErrorBound;

#[test]
fn rms_norm_rows_match_the_reference_within_their_rounding_bound() {
    let column_count: u32 = 1496;
    let case = RmsNormRowsCase {
        input_rows: (0_u16..4488)
            .map(|index| f32::from(index.wrapping_mul(7919) % 2001) / 1000.0 - 1.0)
            .collect(),
        scale: (0_u16..1496)
            .map(|index| 1.0 + f32::from(index % 7) / 8.0)
            .collect(),
        epsilon: 2.0_f32.powi(-20),
        row_count: NonZeroU32::new(3).unwrap(),
        column_count: NonZeroU32::new(column_count).unwrap(),
    };
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let device = kernels.device();
    let bound = RoundingErrorBound {
        rounded_operation_count: column_count + 6,
    }
    .bf16_result_relative_tolerance();
    let kernel_output_rows = case
        .kernel_output_rows(KernelCaseDeviceMemory { device }, &kernels)
        .unwrap();
    let reference_output_rows = case.reference_output_rows().unwrap();

    assert_eq!(
        kernel_output_rows
            .iter()
            .zip(&reference_output_rows)
            .enumerate()
            .filter(|(_, (device_value, reference_value))| {
                (*device_value - *reference_value).abs() > bound * reference_value.abs()
            })
            .map(|(index, _)| index)
            .collect::<Vec<usize>>(),
        Vec::<usize>::new()
    );
}
