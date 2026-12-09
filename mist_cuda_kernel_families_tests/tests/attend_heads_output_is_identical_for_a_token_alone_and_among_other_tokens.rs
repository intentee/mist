use std::num::NonZeroU32;

use mist_attention_query_tile::attention_query_tile::AttentionQueryTile;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::attend_heads_case::AttendHeadsCase;
use mist_cuda_kernel_families_tests::attend_heads_case_key_splitting::AttendHeadsCaseKeySplitting;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;

#[test]
fn attend_heads_output_is_identical_for_a_token_alone_and_among_other_tokens() {
    let values = |count: u32, multiplier: u32, offset: u32| -> Vec<f32> {
        (0..count)
            .map(|index| {
                f32::from(
                    u16::try_from(index.wrapping_add(offset).wrapping_mul(multiplier) % 2001)
                        .unwrap(),
                ) / 1000.0
                    - 1.0
            })
            .collect()
    };
    let case_of = |queries: Vec<f32>,
                   token_page_table_offsets: Vec<u32>,
                   token_positions: Vec<u32>,
                   token_count: u32| AttendHeadsCase {
        queries,
        key_cells: values(3072, 104_729, 0),
        value_cells: values(3072, 1_299_709, 0),
        page_table: vec![5, 1, 3, 0, 4],
        token_page_table_offsets,
        token_positions,
        query_tiles: (0..token_count)
            .map(|token| AttentionQueryTile {
                first_token: token,
                token_count: 1,
            })
            .collect(),
        token_count: NonZeroU32::new(token_count).unwrap(),
        cell_count: NonZeroU32::new(24).unwrap(),
        page_table_entry_count: NonZeroU32::new(5).unwrap(),
        tokens_per_page: NonZeroU32::new(4).unwrap(),
        query_head_count: NonZeroU32::new(4).unwrap(),
        key_value_head_count: NonZeroU32::new(2).unwrap(),
        head_dimension: NonZeroU32::new(64).unwrap(),
        scale: 0.125,
    };
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let device = kernels.device();
    let case_device_memory = KernelCaseDeviceMemory { device };
    let alone = case_of(values(256, 7919, 0), vec![0], vec![10], 1)
        .kernel_output_heads(
            case_device_memory,
            &kernels,
            AttendHeadsCaseKeySplitting::WithinBlocks,
        )
        .unwrap();
    let among_others = case_of(
        [
            values(256, 7919, 11),
            values(256, 7919, 0),
            values(256, 7919, 23),
        ]
        .concat(),
        vec![3, 0, 0],
        vec![6, 10, 2],
        3,
    )
    .kernel_output_heads(
        case_device_memory,
        &kernels,
        AttendHeadsCaseKeySplitting::WithinBlocks,
    )
    .unwrap();

    assert_eq!(
        among_others
            .get(256..512)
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
