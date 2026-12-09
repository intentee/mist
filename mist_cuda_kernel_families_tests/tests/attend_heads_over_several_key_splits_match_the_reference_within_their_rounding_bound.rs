use std::num::NonZeroU32;

use mist_attention_query_tile::attention_query_tile::AttentionQueryTile;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::attend_heads_case::AttendHeadsCase;
use mist_cuda_kernel_families_tests::attend_heads_case_key_splitting::AttendHeadsCaseKeySplitting;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernel_families_tests::tensor_core_attention_rounding_bound::TensorCoreAttentionRoundingBound;

#[test]
fn attend_heads_over_several_key_splits_match_the_reference_within_their_rounding_bound() {
    let values = |count: u32, multiplier: u32| -> Vec<f32> {
        (0..count)
            .map(|index| {
                let code = (u64::from(index) * u64::from(multiplier)) % 1_000_003 % 2001;

                f32::from(u16::try_from(code).unwrap()) / 1000.0 - 1.0
            })
            .collect()
    };
    let head_dimension: u32 = 64;
    let scale_reciprocal: u32 = 8;
    let tokens_per_page: u32 = 64;
    let page_count: u32 = 18;
    let cell_count = page_count * tokens_per_page;
    let max_key_count: u32 = 1101;
    let key_split_keys: u32 = 512;
    let key_scale_of_last_split: u32 = 3;
    let page_table: Vec<u32> = (0..page_count)
        .map(|entry| (entry * 5) % page_count)
        .collect();
    let split_index = |element: u32| -> f32 {
        let cell = element / (2 * head_dimension);
        let entry = page_table
            .iter()
            .position(|&page| page == cell / tokens_per_page);
        let position =
            u32::try_from(entry.unwrap()).unwrap() * tokens_per_page + cell % tokens_per_page;

        f32::from(u16::try_from(position / key_split_keys).unwrap())
    };
    let key_cells = values(cell_count * 2 * head_dimension, 104_729)
        .into_iter()
        .zip(0..)
        .map(|(value, element)| value * (split_index(element) + 1.0))
        .collect();
    let value_cells = values(cell_count * 2 * head_dimension, 1_299_709)
        .into_iter()
        .zip(0..)
        .map(|(value, element)| value + split_index(element))
        .collect();
    let case = AttendHeadsCase {
        queries: values(2 * 4 * head_dimension, 7919),
        key_cells,
        value_cells,
        page_table,
        token_page_table_offsets: vec![0; 2],
        token_positions: vec![max_key_count - 1, 700],
        query_tiles: (0..2)
            .map(|token| AttentionQueryTile {
                first_token: token,
                token_count: 1,
            })
            .collect(),
        token_count: NonZeroU32::new(2).unwrap(),
        cell_count: NonZeroU32::new(cell_count).unwrap(),
        page_table_entry_count: NonZeroU32::new(page_count).unwrap(),
        tokens_per_page: NonZeroU32::new(tokens_per_page).unwrap(),
        query_head_count: NonZeroU32::new(4).unwrap(),
        key_value_head_count: NonZeroU32::new(2).unwrap(),
        head_dimension: NonZeroU32::new(head_dimension).unwrap(),
        scale: 1.0 / f64::from(scale_reciprocal),
    };
    let bound = TensorCoreAttentionRoundingBound {
        head_dimension,
        max_absolute_scaled_score: head_dimension * key_scale_of_last_split / scale_reciprocal,
        max_key_count,
    }
    .rounding_error_bound()
    .unwrap();
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let kernel_output_heads = case
        .kernel_output_heads(
            KernelCaseDeviceMemory {
                device: kernels.device(),
            },
            &kernels,
            AttendHeadsCaseKeySplitting::WithinBlocks,
        )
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
                        > bound.bf16_weighted_average_absolute_tolerance(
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
