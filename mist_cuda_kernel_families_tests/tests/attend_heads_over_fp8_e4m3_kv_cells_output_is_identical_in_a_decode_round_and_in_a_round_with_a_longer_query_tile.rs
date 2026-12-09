use std::num::NonZeroU32;

use mist_attention_query_tile::attention_query_tile::AttentionQueryTile;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::attend_heads_case::AttendHeadsCase;
use mist_cuda_kernel_families_tests::attend_heads_case_key_splitting::AttendHeadsCaseKeySplitting;
use mist_cuda_kernel_families_tests::fp8_e4m3_kv_scale_values::Fp8E4m3KvScaleValues;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;

#[test]
fn attend_heads_over_fp8_e4m3_kv_cells_output_is_identical_in_a_decode_round_and_in_a_round_with_a_longer_query_tile()
 {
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
        queries: values(128 * 12 * head_dimension, 7919),
        key_cells: values(cell_count * 2 * head_dimension, 104_729),
        value_cells: values(cell_count * 2 * head_dimension, 1_299_709),
        page_table: vec![3, 0, 4, 1, 2],
        token_page_table_offsets: vec![0; 128],
        token_positions: (0..128).map(|token| 14 + token % 66).collect(),
        query_tiles,
        token_count: NonZeroU32::new(128).unwrap(),
        cell_count: NonZeroU32::new(cell_count).unwrap(),
        page_table_entry_count: NonZeroU32::new(5).unwrap(),
        tokens_per_page: NonZeroU32::new(16).unwrap(),
        query_head_count: NonZeroU32::new(12).unwrap(),
        key_value_head_count: NonZeroU32::new(2).unwrap(),
        head_dimension: NonZeroU32::new(head_dimension).unwrap(),
        scale: 0.125,
    };
    let scales = Fp8E4m3KvScaleValues {
        key_scale: 0.015_625,
        value_scale: 0.007_812_5,
    };
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let case_device_memory = KernelCaseDeviceMemory {
        device: kernels.device(),
    };
    let output_bits = |query_tiles: Vec<AttentionQueryTile>| -> Vec<u64> {
        case_of(query_tiles)
            .kernel_output_heads_over_fp8_e4m3_cells(
                case_device_memory,
                &kernels,
                scales,
                AttendHeadsCaseKeySplitting::WithinBlocks,
            )
            .unwrap()
            .iter()
            .map(|value| value.to_bits())
            .collect()
    };

    let single_token_tiles = |first_token: u32| {
        (first_token..128).map(|token| AttentionQueryTile {
            first_token: token,
            token_count: 1,
        })
    };

    assert_eq!(
        output_bits(single_token_tiles(0).collect()),
        output_bits(
            std::iter::once(AttentionQueryTile {
                first_token: 0,
                token_count: 2,
            })
            .chain(single_token_tiles(2))
            .collect()
        )
    );
}
