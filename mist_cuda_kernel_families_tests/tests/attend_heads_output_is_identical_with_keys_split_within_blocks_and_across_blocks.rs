use std::num::NonZeroU32;

use mist_attention_query_tile::attention_query_tile::AttentionQueryTile;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::attend_heads_case::AttendHeadsCase;
use mist_cuda_kernel_families_tests::attend_heads_case_key_splitting::AttendHeadsCaseKeySplitting;
use mist_cuda_kernel_families_tests::fp8_e4m3_kv_scale_values::Fp8E4m3KvScaleValues;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;

#[test]
fn attend_heads_output_is_identical_with_keys_split_within_blocks_and_across_blocks() {
    let values = |count: u32, multiplier: u32| -> Vec<f32> {
        (0..count)
            .map(|index| {
                f32::from(
                    u16::try_from((u64::from(index) * u64::from(multiplier)) % 1_000_003 % 2001)
                        .unwrap(),
                ) / 1000.0
                    - 1.0
            })
            .collect()
    };
    let head_dimension: u32 = 64;
    let tokens_per_page: u32 = 64;
    let page_count: u32 = 19;
    let cell_count = page_count * tokens_per_page;
    let token_positions = vec![1100, 600, 300, 1215];
    let case = AttendHeadsCase {
        queries: values(4 * 4 * head_dimension, 7919),
        key_cells: values(cell_count * 2 * head_dimension, 104_729),
        value_cells: values(cell_count * 2 * head_dimension, 1_299_709),
        page_table: (0..page_count)
            .map(|entry| (entry * 7) % page_count)
            .collect(),
        token_page_table_offsets: vec![0; 4],
        token_positions,
        query_tiles: (0..4)
            .map(|token| AttentionQueryTile {
                first_token: token,
                token_count: 1,
            })
            .collect(),
        token_count: NonZeroU32::new(4).unwrap(),
        cell_count: NonZeroU32::new(cell_count).unwrap(),
        page_table_entry_count: NonZeroU32::new(page_count).unwrap(),
        tokens_per_page: NonZeroU32::new(tokens_per_page).unwrap(),
        query_head_count: NonZeroU32::new(4).unwrap(),
        key_value_head_count: NonZeroU32::new(2).unwrap(),
        head_dimension: NonZeroU32::new(head_dimension).unwrap(),
        scale: 0.125,
    };
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let case_device_memory = KernelCaseDeviceMemory {
        device: kernels.device(),
    };
    let scales = Fp8E4m3KvScaleValues {
        key_scale: 0.007_812_5,
        value_scale: 0.007_812_5,
    };
    let bits =
        |outputs: Vec<f64>| -> Vec<u64> { outputs.iter().map(|value| value.to_bits()).collect() };

    assert_eq!(
        bits(
            case.kernel_output_heads(
                case_device_memory,
                &kernels,
                AttendHeadsCaseKeySplitting::WithinBlocks
            )
            .unwrap()
        ),
        bits(
            case.kernel_output_heads(
                case_device_memory,
                &kernels,
                AttendHeadsCaseKeySplitting::AcrossBlocks
            )
            .unwrap()
        )
    );
    assert_eq!(
        bits(
            case.kernel_output_heads_over_fp8_e4m3_cells(
                case_device_memory,
                &kernels,
                scales,
                AttendHeadsCaseKeySplitting::WithinBlocks
            )
            .unwrap()
        ),
        bits(
            case.kernel_output_heads_over_fp8_e4m3_cells(
                case_device_memory,
                &kernels,
                scales,
                AttendHeadsCaseKeySplitting::AcrossBlocks
            )
            .unwrap()
        )
    );
}
