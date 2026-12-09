use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_embedding_lookup_kernels::embedding_lookup_kernels::EmbeddingLookupKernels;
use mist_cuda_embedding_lookup_kernels::gather_embedding_rows::GatherEmbeddingRows;

#[test]
fn gathered_f32_rows_are_the_bfloat16_rounding_of_their_embedding_rows() {
    let device = CudaDevice::open(0).unwrap();
    let kernels = EmbeddingLookupKernels::load(&device).unwrap();
    let embedding_rows: Vec<u8> = [
        1.0_f32,
        f32::from_bits(0x3f80_8000),
        f32::from_bits(0x3f81_8000),
        -2.5,
        f32::from_bits(0x3f80_0001),
        3.0,
    ]
    .into_iter()
    .flat_map(f32::to_le_bytes)
    .collect();
    let token_ids: Vec<u8> = [1_u32, 0].into_iter().flat_map(u32::to_le_bytes).collect();
    let embedding_rows_allocation = device.allocate_memory(embedding_rows.len()).unwrap();
    let token_ids_allocation = device.allocate_memory(token_ids.len()).unwrap();
    let gathered_rows_allocation = device.allocate_memory(12).unwrap();
    let mut gathered_rows = [0_u8; 12];

    device
        .copy_to_device(&embedding_rows_allocation, 0, &embedding_rows)
        .unwrap();
    device
        .copy_to_device(&token_ids_allocation, 0, &token_ids)
        .unwrap();
    kernels
        .gather_f32_embedding_rows(
            &device,
            GatherEmbeddingRows {
                embedding_rows: *embedding_rows_allocation,
                embedding_row_count: NonZeroU32::new(2).unwrap(),
                column_count: NonZeroU32::new(3).unwrap(),
                token_ids: *token_ids_allocation,
                token_count: NonZeroU32::new(2).unwrap(),
                gathered_rows: *gathered_rows_allocation,
            },
        )
        .unwrap();
    device
        .copy_from_device(&gathered_rows_allocation, 0, &mut gathered_rows)
        .unwrap();

    assert_eq!(
        gathered_rows.to_vec(),
        [0xc020_u16, 0x3f80, 0x4040, 0x3f80, 0x3f80, 0x3f82]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect::<Vec<u8>>()
    );
}
