use std::num::NonZeroU32;

use mist_attention_query_tile::attention_query_tile::AttentionQueryTile;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::attend_heads_case::AttendHeadsCase;
use mist_cuda_kernel_families_tests::attend_heads_case_key_splitting::AttendHeadsCaseKeySplitting;
use mist_cuda_kernel_families_tests::fp8_e4m3_kv_scale_values::Fp8E4m3KvScaleValues;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;

#[test]
fn attention_over_fp8_e4m3_kv_cells_equals_attention_over_their_dequantized_bf16_cells() {
    let cell_count: u32 = 304;
    let head_dimension: u32 = 64;
    let key_value_head_count: u32 = 2;
    let cell_values = |seed: u32| -> Vec<f32> {
        (0..cell_count * key_value_head_count * head_dimension)
            .map(|index| {
                f32::from(u16::try_from(index.wrapping_mul(seed) % 4001).unwrap()) / 1000.0 - 2.0
            })
            .collect()
    };
    let case = AttendHeadsCase {
        queries: (0..3 * 4 * head_dimension)
            .map(|index| {
                f32::from(u16::try_from(index.wrapping_mul(7919) % 2001).unwrap()) / 1000.0 - 1.0
            })
            .collect(),
        key_cells: cell_values(104_729),
        value_cells: cell_values(15_485_863),
        page_table: (0..20).collect(),
        token_page_table_offsets: vec![0, 0, 0],
        token_positions: vec![17, 150, 299],
        query_tiles: (0..3)
            .map(|token| AttentionQueryTile {
                first_token: token,
                token_count: 1,
            })
            .collect(),
        token_count: NonZeroU32::new(3).unwrap(),
        cell_count: NonZeroU32::new(cell_count).unwrap(),
        page_table_entry_count: NonZeroU32::new(20).unwrap(),
        tokens_per_page: NonZeroU32::new(16).unwrap(),
        query_head_count: NonZeroU32::new(4).unwrap(),
        key_value_head_count: NonZeroU32::new(key_value_head_count).unwrap(),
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

    assert_eq!(
        case.kernel_output_heads_over_fp8_e4m3_cells(
            case_device_memory,
            &kernels,
            scales,
            AttendHeadsCaseKeySplitting::WithinBlocks
        )
        .unwrap(),
        case.with_cells_dequantized_from_fp8_e4m3(scales)
            .unwrap()
            .kernel_output_heads(
                case_device_memory,
                &kernels,
                AttendHeadsCaseKeySplitting::WithinBlocks
            )
            .unwrap()
    );
}
