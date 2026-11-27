use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels_tests::attend_heads_case::AttendHeadsCase;
use mist_cuda_kernels_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernels_tests::rounding_error_bound::RoundingErrorBound;

#[test]
fn attend_heads_match_the_reference_within_their_rounding_bound() {
    let values = |count: u32, multiplier: u32| -> Vec<f32> {
        (0..count)
            .map(|index| {
                f32::from(u16::try_from(index.wrapping_mul(multiplier) % 2001).unwrap()) / 1000.0
                    - 1.0
            })
            .collect()
    };
    let head_dimension: u32 = 64;
    let max_key_count: u32 = 11;
    let score_range_bound: u32 = 16;
    let case = AttendHeadsCase {
        queries: values(768, 7919),
        key_cells: values(3072, 104_729),
        value_cells: values(3072, 1_299_709),
        page_table: vec![5, 1, 3, 0, 4],
        token_page_table_offsets: vec![0, 0, 3],
        token_positions: vec![2, 10, 6],
        token_count: NonZeroU32::new(3).unwrap(),
        cell_count: NonZeroU32::new(24).unwrap(),
        page_table_entry_count: NonZeroU32::new(5).unwrap(),
        tokens_per_page: NonZeroU32::new(4).unwrap(),
        query_head_count: NonZeroU32::new(4).unwrap(),
        key_value_head_count: NonZeroU32::new(2).unwrap(),
        head_dimension: NonZeroU32::new(head_dimension).unwrap(),
        scale: 0.125,
    };
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
    let device = kernels.device();
    let bound = RoundingErrorBound {
        rounded_operation_count: head_dimension + 3 * max_key_count + 4 + 2 * score_range_bound,
    };
    let kernel_output_heads = case
        .kernel_output_heads(KernelCaseDeviceMemory { device }, &kernels)
        .unwrap();
    let reference_output_heads = case.reference_output_heads().unwrap();
    let sums_of_absolute_weighted_values = case.sums_of_absolute_weighted_values().unwrap();

    assert_eq!(
        kernel_output_heads
            .iter()
            .zip(&reference_output_heads)
            .zip(&sums_of_absolute_weighted_values)
            .enumerate()
            .filter(
                |(_, ((kernel_value, reference_value), sum_of_absolute_weighted_values))| {
                    (*kernel_value - *reference_value).abs()
                        > bound.bf16_dot_product_absolute_tolerance(
                            **reference_value,
                            **sum_of_absolute_weighted_values,
                        )
                }
            )
            .map(|(index, _)| index)
            .collect::<Vec<usize>>(),
        Vec::<usize>::new()
    );
}
