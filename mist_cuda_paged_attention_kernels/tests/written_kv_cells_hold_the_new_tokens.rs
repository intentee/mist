use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_paged_attention_kernels::kv_cache_element::KvCacheElement;
use mist_cuda_paged_attention_kernels::kv_cells::KvCells;
use mist_cuda_paged_attention_kernels::paged_attention_kernels::PagedAttentionKernels;
use mist_cuda_paged_attention_kernels::token_key_ranges::TokenKeyRanges;
use mist_cuda_paged_attention_kernels::write_kv_cells::WriteKvCells;

#[test]
fn written_kv_cells_hold_the_new_tokens() {
    let device = CudaDevice::open(0).unwrap();
    let kernels = PagedAttentionKernels::load(&device).unwrap();
    let new_keys: Vec<u8> = (1_u16..=8).flat_map(u16::to_le_bytes).collect();
    let new_values: Vec<u8> = (101_u16..=108).flat_map(u16::to_le_bytes).collect();
    let page_table: Vec<u8> = [1_u32, 0].into_iter().flat_map(u32::to_le_bytes).collect();
    let token_page_table_offsets: Vec<u8> =
        [0_u32, 0].into_iter().flat_map(u32::to_le_bytes).collect();
    let token_positions: Vec<u8> = [1_u32, 2].into_iter().flat_map(u32::to_le_bytes).collect();
    let new_keys_allocation = device.allocate_memory(new_keys.len()).unwrap();
    let new_values_allocation = device.allocate_memory(new_values.len()).unwrap();
    let page_table_allocation = device.allocate_memory(page_table.len()).unwrap();
    let token_page_table_offsets_allocation = device
        .allocate_memory(token_page_table_offsets.len())
        .unwrap();
    let token_positions_allocation = device.allocate_memory(token_positions.len()).unwrap();
    let key_cells_allocation = device.allocate_memory(32).unwrap();
    let value_cells_allocation = device.allocate_memory(32).unwrap();
    let mut slots = [0_u8; 64];

    device
        .copy_to_device(&new_keys_allocation, 0, &new_keys)
        .unwrap();
    device
        .copy_to_device(&new_values_allocation, 0, &new_values)
        .unwrap();
    device
        .copy_to_device(&page_table_allocation, 0, &page_table)
        .unwrap();
    device
        .copy_to_device(
            &token_page_table_offsets_allocation,
            0,
            &token_page_table_offsets,
        )
        .unwrap();
    device
        .copy_to_device(&token_positions_allocation, 0, &token_positions)
        .unwrap();
    device
        .copy_to_device(&key_cells_allocation, 0, &[0; 32])
        .unwrap();
    device
        .copy_to_device(&value_cells_allocation, 0, &[0; 32])
        .unwrap();
    kernels
        .write_kv_cells(
            &device,
            WriteKvCells {
                new_keys: *new_keys_allocation,
                new_values: *new_values_allocation,
                token_count: NonZeroU32::new(2).unwrap(),
                kv_cells: KvCells {
                    key_cells: *key_cells_allocation,
                    value_cells: *value_cells_allocation,
                    kv_page_count: NonZeroU32::new(2).unwrap(),
                    elements_per_kv_page: NonZeroU32::new(8).unwrap(),
                    tokens_per_page: NonZeroU32::new(2).unwrap(),
                    key_value_head_count: NonZeroU32::new(2).unwrap(),
                    head_dimension: NonZeroU32::new(2).unwrap(),
                    element: KvCacheElement::Bf16,
                },
                token_key_ranges: TokenKeyRanges {
                    page_table: *page_table_allocation,
                    page_table_entry_count: NonZeroU32::new(2).unwrap(),
                    token_page_table_offsets: *token_page_table_offsets_allocation,
                    token_positions: *token_positions_allocation,
                },
            },
        )
        .unwrap();
    device
        .copy_from_device(&key_cells_allocation, 0, &mut slots[..32])
        .unwrap();
    device
        .copy_from_device(&value_cells_allocation, 0, &mut slots[32..])
        .unwrap();

    assert_eq!(
        slots.to_vec(),
        [
            [5_u16, 6, 7, 8, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4],
            [
                105, 106, 107, 108, 0, 0, 0, 0, 0, 0, 0, 0, 101, 102, 103, 104
            ],
        ]
        .concat()
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect::<Vec<u8>>()
    );
}
