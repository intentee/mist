use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernel_families_tests::kernel_families_tests_error::KernelFamiliesTestsError;
use mist_cuda_kernel_families_tests::linear_rows_case::LinearRowsCase;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;

#[test]
fn linear_rows_output_is_identical_for_a_row_alone_and_among_other_rows() {
    let row = |offset: u32| -> Vec<f32> {
        (0_u32..1496)
            .map(|index| {
                f32::from(
                    u16::try_from(index.wrapping_add(offset).wrapping_mul(7919) % 2001).unwrap(),
                ) / 1000.0
                    - 1.0
            })
            .collect()
    };
    let case_of = |input_rows: Vec<f32>, row_count: u32| LinearRowsCase {
        input_dtype: &Bf16Dtype,
        input_rows,
        weight_dtype: &Bf16Dtype,
        weight: (0_u32..1_645_600)
            .map(|index| {
                f32::from(u16::try_from(index.wrapping_mul(104_729) % 2003).unwrap()) / 2000.0 - 0.5
            })
            .collect(),
        row_count: NonZeroU32::new(row_count).unwrap(),
        input_column_count: NonZeroU32::new(1496).unwrap(),
        output_column_count: NonZeroU32::new(1100).unwrap(),
    };
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let device = kernels.device();
    let case_device_memory = KernelCaseDeviceMemory { device };
    let alone = case_of(row(0), 1)
        .kernel_output_rows(case_device_memory, &Bf16Dtype, |linear_rows| {
            kernels
                .dense_projection()
                .linear_rows(kernels.device(), linear_rows)
                .map_err(KernelFamiliesTestsError::DenseProjectionKernelNotRun)
        })
        .unwrap();
    let among_others = case_of(
        [11, 0]
            .into_iter()
            .chain((1_u32..69).map(|other_row| other_row * 13 + 100))
            .flat_map(row)
            .collect(),
        70,
    )
    .kernel_output_rows(case_device_memory, &Bf16Dtype, |linear_rows| {
        kernels
            .dense_projection()
            .linear_rows(kernels.device(), linear_rows)
            .map_err(KernelFamiliesTestsError::DenseProjectionKernelNotRun)
    })
    .unwrap();

    assert_eq!(
        among_others
            .get(1100..2200)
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
