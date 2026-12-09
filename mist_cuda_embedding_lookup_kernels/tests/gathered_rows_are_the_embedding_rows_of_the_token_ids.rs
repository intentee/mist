use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_embedding_lookup_kernels::embedding_lookup_kernels::EmbeddingLookupKernels;
use mist_cuda_embedding_lookup_kernels::gather_embedding_rows::GatherEmbeddingRows;

#[test]
fn gathered_rows_are_the_embedding_rows_of_the_token_ids() {
    let device = CudaDevice::open(0).unwrap();
    let kernels = EmbeddingLookupKernels::load(&device).unwrap();
    let embedding_rows: Vec<u8> = (0_u16..12).flat_map(u16::to_le_bytes).collect();
    let token_ids: Vec<u8> = [2_u32, 0, 2]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    let embedding_rows_allocation = device.allocate_memory(embedding_rows.len()).unwrap();
    let token_ids_allocation = device.allocate_memory(token_ids.len()).unwrap();
    let gathered_rows_allocation = device.allocate_memory(18).unwrap();
    let mut gathered_rows = [0_u8; 18];

    device
        .copy_to_device(&embedding_rows_allocation, 0, &embedding_rows)
        .unwrap();
    device
        .copy_to_device(&token_ids_allocation, 0, &token_ids)
        .unwrap();
    kernels
        .gather_embedding_rows(
            &device,
            GatherEmbeddingRows {
                embedding_rows: *embedding_rows_allocation,
                embedding_row_count: NonZeroU32::new(4).unwrap(),
                column_count: NonZeroU32::new(3).unwrap(),
                token_ids: *token_ids_allocation,
                token_count: NonZeroU32::new(3).unwrap(),
                gathered_rows: *gathered_rows_allocation,
            },
        )
        .unwrap();
    device
        .copy_from_device(&gathered_rows_allocation, 0, &mut gathered_rows)
        .unwrap();
    kernels.unload(&device).unwrap();

    assert_eq!(
        gathered_rows.to_vec(),
        [6_u16, 7, 8, 0, 1, 2, 6, 7, 8]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect::<Vec<u8>>()
    );
}
