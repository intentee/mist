use std::num::NonZeroU32;

use mist_attention_query_tile::attention_query_tile::AttentionQueryTile;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::attend_heads_case::AttendHeadsCase;
use mist_cuda_kernel_families_tests::attend_heads_case_key_splitting::AttendHeadsCaseKeySplitting;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;

#[test]
fn attend_heads_output_is_identical_for_tokens_in_one_query_tile_and_each_in_its_own() {
    let values = |count: u32, multiplier: u32| -> Vec<f32> {
        (0..count)
            .map(|index| {
                f32::from(u16::try_from(index.wrapping_mul(multiplier) % 2001).unwrap()) / 1000.0
                    - 1.0
            })
            .collect()
    };
    let head_dimension: u32 = 64;
    let cell_count: u32 = 80;
    let case_of = |query_tiles: Vec<AttentionQueryTile>| AttendHeadsCase {
        queries: values(4 * 4 * head_dimension, 7919),
        key_cells: values(cell_count * 2 * head_dimension, 104_729),
        value_cells: values(cell_count * 2 * head_dimension, 1_299_709),
        page_table: vec![3, 0, 4, 1, 2],
        token_page_table_offsets: vec![0, 0, 0, 0],
        token_positions: vec![66, 67, 68, 69],
        query_tiles,
        token_count: NonZeroU32::new(4).unwrap(),
        cell_count: NonZeroU32::new(cell_count).unwrap(),
        page_table_entry_count: NonZeroU32::new(5).unwrap(),
        tokens_per_page: NonZeroU32::new(16).unwrap(),
        query_head_count: NonZeroU32::new(4).unwrap(),
        key_value_head_count: NonZeroU32::new(2).unwrap(),
        head_dimension: NonZeroU32::new(head_dimension).unwrap(),
        scale: 0.125,
    };
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let case_device_memory = KernelCaseDeviceMemory {
        device: kernels.device(),
    };
    let output_bits = |query_tiles: Vec<AttentionQueryTile>| -> Vec<u64> {
        case_of(query_tiles)
            .kernel_output_heads(
                case_device_memory,
                &kernels,
                AttendHeadsCaseKeySplitting::WithinBlocks,
            )
            .unwrap()
            .iter()
            .map(|value| value.to_bits())
            .collect()
    };

    assert_eq!(
        output_bits(vec![AttentionQueryTile {
            first_token: 0,
            token_count: 4,
        }]),
        output_bits(
            (0..4)
                .map(|token| AttentionQueryTile {
                    first_token: token,
                    token_count: 1,
                })
                .collect()
        )
    );
}
