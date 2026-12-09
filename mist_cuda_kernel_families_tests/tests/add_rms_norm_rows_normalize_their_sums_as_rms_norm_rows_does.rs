use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::add_rms_norm_rows_case::AddRmsNormRowsCase;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;

#[test]
fn add_rms_norm_rows_normalize_their_sums_as_rms_norm_rows_does() {
    let case =
        AddRmsNormRowsCase::seeded(NonZeroU32::new(3).unwrap(), NonZeroU32::new(1496).unwrap())
            .unwrap();
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let case_device_memory = KernelCaseDeviceMemory {
        device: kernels.device(),
    };
    let output = case.kernel_output(case_device_memory, &kernels).unwrap();
    let normalized_alone = case
        .rms_norm_case_of(output.sum_rows)
        .kernel_output_rows(case_device_memory, &kernels)
        .unwrap();

    assert_eq!(
        output
            .normalized_rows
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<u64>>(),
        normalized_alone
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<u64>>()
    );
}
