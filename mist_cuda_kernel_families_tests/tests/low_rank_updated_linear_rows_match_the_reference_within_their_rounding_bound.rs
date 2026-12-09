use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernel_families_tests::linear_rows_case::LinearRowsCase;
use mist_cuda_kernel_families_tests::low_rank_update_case::LowRankUpdateCase;
use mist_cuda_kernel_families_tests::rounding_error_bound::RoundingErrorBound;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;

#[test]
fn low_rank_updated_linear_rows_match_the_reference_within_their_rounding_bound() {
    let input_column_count: u32 = 1500;
    let rank: u32 = 16;
    let case = LowRankUpdateCase {
        linear_rows_case: LinearRowsCase {
            input_dtype: &Bf16Dtype,
            input_rows: (0_u32..4500)
                .map(|index| {
                    f32::from(u16::try_from(index.wrapping_mul(7919) % 2001).unwrap()) / 1000.0
                        - 1.0
                })
                .collect(),
            weight_dtype: &Bf16Dtype,
            weight: (0_u32..1_650_000)
                .map(|index| {
                    f32::from(u16::try_from(index.wrapping_mul(104_729) % 2003).unwrap()) / 2000.0
                        - 0.5
                })
                .collect(),
            row_count: NonZeroU32::new(3).unwrap(),
            input_column_count: NonZeroU32::new(input_column_count).unwrap(),
            output_column_count: NonZeroU32::new(1100).unwrap(),
        },
        low_rank_rows: (0_u32..48)
            .map(|index| {
                f32::from(u16::try_from(index.wrapping_mul(613) % 1009).unwrap()) / 100.0 - 5.0
            })
            .collect(),
        up_weight: (0_u32..17_600)
            .map(|index| {
                f32::from(u16::try_from(index.wrapping_mul(389) % 997).unwrap()) / 10_000.0 - 0.05
            })
            .collect(),
        rank: NonZeroU32::new(rank).unwrap(),
        scale: 2.0,
    };
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let kernel_output_rows = case
        .kernel_output_rows(
            KernelCaseDeviceMemory {
                device: kernels.device(),
            },
            &kernels,
        )
        .unwrap();
    let reference_output_rows = case.reference_output_rows().unwrap();
    let absolute_tolerances = case
        .absolute_tolerances(
            RoundingErrorBound {
                rounded_operation_count: input_column_count,
            },
            RoundingErrorBound {
                rounded_operation_count: rank,
            },
        )
        .unwrap();

    assert_eq!(
        kernel_output_rows
            .iter()
            .zip(&reference_output_rows)
            .zip(&absolute_tolerances)
            .enumerate()
            .filter(
                |(_, ((device_value, reference_value), absolute_tolerance))| {
                    (*device_value - *reference_value).abs() > **absolute_tolerance
                }
            )
            .map(|(index, _)| index)
            .collect::<Vec<usize>>(),
        Vec::<usize>::new()
    );
}
