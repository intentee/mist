use std::num::NonZeroU32;

use mist_attention_query_tile::attention_query_tile::AttentionQueryTile;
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
    let scale_reciprocal: u32 = 8;
    let tokens_per_page: u32 = 4;
    let long_token_page_count: u32 = 63;
    let short_token_pages: [u32; 5] = [5, 1, 3, 0, 4];
    let long_token_first_page = 6;
    let page_count = long_token_first_page + long_token_page_count;
    let cell_value_count = page_count * tokens_per_page * 2 * head_dimension;
    let token_positions = vec![2, 10, 6, 250];
    let max_key_count: u32 = 251;
    let case = AttendHeadsCase {
        queries: values(4 * 4 * head_dimension, 7919),
        key_cells: values(cell_value_count, 104_729),
        value_cells: values(cell_value_count, 1_299_709),
        page_table: short_token_pages
            .into_iter()
            .chain(
                (0..long_token_page_count)
                    .map(|entry| long_token_first_page + (entry * 29) % long_token_page_count),
            )
            .collect(),
        token_page_table_offsets: vec![0, 0, 3, 5],
        token_positions,
        query_tiles: vec![
            AttentionQueryTile {
                first_token: 0,
                token_count: 2,
            },
            AttentionQueryTile {
                first_token: 2,
                token_count: 1,
            },
            AttentionQueryTile {
                first_token: 3,
                token_count: 1,
            },
        ],
        token_count: NonZeroU32::new(4).unwrap(),
        cell_count: NonZeroU32::new(page_count * tokens_per_page).unwrap(),
        page_table_entry_count: NonZeroU32::new(5 + long_token_page_count).unwrap(),
        tokens_per_page: NonZeroU32::new(tokens_per_page).unwrap(),
        query_head_count: NonZeroU32::new(4).unwrap(),
        key_value_head_count: NonZeroU32::new(2).unwrap(),
        head_dimension: NonZeroU32::new(head_dimension).unwrap(),
        scale: 1.0 / f64::from(scale_reciprocal),
    };
    let threads_per_warp: u32 = 32;
    let butterfly_level_count = threads_per_warp.ilog2();
    let max_absolute_score = head_dimension / scale_reciprocal;
    let score_range_bound = 2 * max_absolute_score + 1;
    let tile_count = max_key_count.div_ceil(head_dimension);
    let score_rounded_operation_count =
        head_dimension / threads_per_warp + butterfly_level_count + 2;
    let exponential_rounded_operation_count = 5;
    let weight_exponent_rounded_operation_count =
        score_rounded_operation_count * max_absolute_score + 1 + tile_count * score_range_bound;
    let weight_rounded_operation_count =
        weight_exponent_rounded_operation_count + tile_count * exponential_rounded_operation_count;
    let numerator_rounded_operation_count =
        weight_rounded_operation_count + max_key_count + tile_count;
    let denominator_rounded_operation_count =
        weight_rounded_operation_count + 2 * butterfly_level_count + tile_count;
    let bound = RoundingErrorBound {
        rounded_operation_count: numerator_rounded_operation_count
            + 2 * denominator_rounded_operation_count,
    };
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
    let device = kernels.device();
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
