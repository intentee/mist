use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::affine_rows_case::AffineRowsCase;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernel_families_tests::linear_rows_case::LinearRowsCase;
use mist_cuda_kernel_families_tests::rounding_error_bound::RoundingErrorBound;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_dtype_f32::f32_dtype::F32Dtype;

#[test]
fn f32_affine_rows_match_the_reference_within_their_rounding_bound() {
    let input_column_count: u32 = 1500;
    let case = AffineRowsCase {
        projection: LinearRowsCase {
            input_rows: (0_u32..4500)
                .map(|index| {
                    f32::from(u16::try_from(index.wrapping_mul(7919) % 2001).unwrap()) / 1000.0
                        - 1.0
                })
                .collect(),
            input_dtype: &F32Dtype,
            weight: (0_u32..1_650_000)
                .map(|index| {
                    f32::from(u16::try_from(index.wrapping_mul(104_729) % 2003).unwrap()) / 2000.0
                        - 0.5
                })
                .collect(),
            weight_dtype: &Bf16Dtype,
            row_count: NonZeroU32::new(3).unwrap(),
            input_column_count: NonZeroU32::new(input_column_count).unwrap(),
            output_column_count: NonZeroU32::new(1100).unwrap(),
        },
        bias: (0_u32..1100)
            .map(|index| {
                f32::from(u16::try_from(index.wrapping_mul(613) % 997).unwrap()) / 500.0 - 1.0
            })
            .collect(),
    };
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let bound = RoundingErrorBound {
        rounded_operation_count: input_column_count + 1,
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
    let sums_of_absolute_terms = case.sums_of_absolute_terms().unwrap();

    assert_eq!(
        kernel_output_rows
            .iter()
            .zip(&reference_output_rows)
            .zip(&sums_of_absolute_terms)
            .enumerate()
            .filter(
                |(_, ((device_value, reference_value), sum_of_absolute_terms))| {
                    (*device_value - *reference_value).abs()
                        > bound.f32_dot_product_absolute_tolerance(**sum_of_absolute_terms)
                }
            )
            .map(|(index, _)| index)
            .collect::<Vec<usize>>(),
        Vec::<usize>::new()
    );
}
