use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernel_families_tests::rms_norm_rows_case::RmsNormRowsCase;

#[test]
fn rms_norm_rows_output_is_identical_for_a_row_alone_and_among_other_rows() {
    let row = |offset: u16| -> Vec<f32> {
        (0_u16..1496)
            .map(|index| {
                f32::from(index.wrapping_add(offset).wrapping_mul(7919) % 2001) / 1000.0 - 1.0
            })
            .collect()
    };
    let case_of = |input_rows: Vec<f32>, row_count: u32| RmsNormRowsCase {
        input_rows,
        scale: (0_u16..1496)
            .map(|index| 1.0 + f32::from(index % 7) / 8.0)
            .collect(),
        epsilon: 2.0_f32.powi(-20),
        row_count: NonZeroU32::new(row_count).unwrap(),
        column_count: NonZeroU32::new(1496).unwrap(),
    };
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let device = kernels.device();
    let alone = case_of(row(0), 1)
        .kernel_output_rows(KernelCaseDeviceMemory { device }, &kernels)
        .unwrap();
    let among_others = case_of([row(11), row(0), row(23)].concat(), 3)
        .kernel_output_rows(KernelCaseDeviceMemory { device }, &kernels)
        .unwrap();

    assert_eq!(
        among_others
            .get(1496..2992)
            .unwrap()
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<u64>>(),
        alone
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<u64>>()
    );
}
