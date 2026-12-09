use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_paged_attention_kernels::kv_cache_element::KvCacheElement;
use mist_cuda_paged_attention_kernels::kv_cells::KvCells;
use mist_cuda_paged_attention_kernels::paged_attention_kernels::PagedAttentionKernels;
use mist_cuda_paged_attention_kernels::static_kv_cache_scales::StaticKvCacheScales;
use mist_cuda_paged_attention_kernels::token_key_ranges::TokenKeyRanges;
use mist_cuda_paged_attention_kernels::write_kv_cells::WriteKvCells;

#[test]
fn written_fp8_e4m3_kv_cells_encode_new_keys_and_values_divided_by_the_static_key_and_value_scales()
{
    let device = CudaDevice::open(0).unwrap();
    let kernels = PagedAttentionKernels::load(&device).unwrap();
    let bf16_bytes = |values: [f32; 8]| -> Vec<u8> {
        values
            .into_iter()
            .flat_map(|value| u16::try_from(value.to_bits() >> 16).unwrap().to_le_bytes())
            .collect()
    };
    let uploaded = |bytes: &[u8]| {
        let allocation = device.allocate_memory(bytes.len()).unwrap();

        device.copy_to_device(&allocation, 0, bytes).unwrap();

        allocation
    };
    let new_keys = uploaded(&bf16_bytes([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]));
    let new_values = uploaded(&bf16_bytes([3.0, 6.0, 9.0, 12.0, 15.0, 18.0, 21.0, 24.0]));
    let page_table = uploaded(
        &[1_u32, 0]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<u8>>(),
    );
    let token_page_table_offsets = uploaded(
        &[0_u32, 0]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<u8>>(),
    );
    let token_positions = uploaded(
        &[1_u32, 2]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<u8>>(),
    );
    let key_scale = uploaded(&0.5_f32.to_le_bytes());
    let value_scale = uploaded(&3.0_f32.to_le_bytes());
    let key_cells = uploaded(&[0; 16]);
    let value_cells = uploaded(&[0; 16]);
    let mut cells = [0_u8; 32];

    kernels
        .write_kv_cells(
            &device,
            WriteKvCells {
                new_keys: *new_keys,
                new_values: *new_values,
                token_count: NonZeroU32::new(2).unwrap(),
                kv_cells: KvCells {
                    key_cells: *key_cells,
                    value_cells: *value_cells,
                    kv_page_count: NonZeroU32::new(2).unwrap(),
                    elements_per_kv_page: NonZeroU32::new(8).unwrap(),
                    tokens_per_page: NonZeroU32::new(2).unwrap(),
                    key_value_head_count: NonZeroU32::new(2).unwrap(),
                    head_dimension: NonZeroU32::new(2).unwrap(),
                    element: KvCacheElement::Fp8E4m3(StaticKvCacheScales {
                        key_scale: *key_scale,
                        value_scale: *value_scale,
                    }),
                },
                token_key_ranges: TokenKeyRanges {
                    page_table: *page_table,
                    page_table_entry_count: NonZeroU32::new(2).unwrap(),
                    token_page_table_offsets: *token_page_table_offsets,
                    token_positions: *token_positions,
                },
            },
        )
        .unwrap();
    device
        .copy_from_device(&key_cells, 0, &mut cells[..16])
        .unwrap();
    device
        .copy_from_device(&value_cells, 0, &mut cells[16..])
        .unwrap();

    assert_eq!(
        cells,
        [
            0x52, 0x54, 0x56, 0x58, 0, 0, 0, 0, 0, 0, 0, 0, 0x40, 0x48, 0x4c, 0x50, 0x4a, 0x4c,
            0x4e, 0x50, 0, 0, 0, 0, 0, 0, 0, 0, 0x38, 0x40, 0x44, 0x48,
        ]
    );
}
