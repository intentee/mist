use std::error::Error;
use std::num::NonZeroU32;

use mist_cuda_dependent_launch::dependent_launch::DependentLaunch;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_device_allocation::CudaDeviceAllocation;
use mist_cuda_driver_api::cuda_stream::CudaStream;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_qwen4_sparse_attention_kernels::commit_qsa_tail_history::CommitQsaTailHistory;
use mist_cuda_qwen4_sparse_attention_kernels::compress_index_keys::CompressIndexKeys;
use mist_cuda_qwen4_sparse_attention_kernels::qwen4_sparse_attention_launch::Qwen4SparseAttentionLaunch;
use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;

fn allocate_qsa_tail_buffers(device: &CudaDevice) -> Result<QsaTailTestBuffers, Box<dyn Error>> {
    let mem = KernelCaseDeviceMemory { device };
    let qk_two_layers: Vec<f32> = (0_u16..192)
        .map(|index| (f32::from(index.checked_rem(17).unwrap_or(0)) - 8.0_f32) * 0.2_f32)
        .collect();
    let initial_tail: Vec<f32> = (0_u16..48)
        .map(|index| (f32::from(index.checked_rem(9).unwrap_or(0)) - 4.0_f32) * 0.15_f32)
        .collect();
    let tail_bytes = Bf16Dtype.encode_from_f32(&initial_tail);
    let inv_freq: Vec<u8> = [1.0_f32, 0.25_f32]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let page_table_bytes: Vec<u8> = [0_u32, 1].into_iter().flat_map(u32::to_le_bytes).collect();
    Ok(QsaTailTestBuffers {
        qk: mem.uploaded(&Bf16Dtype.encode_from_f32(&qk_two_layers))?,
        k_norm: mem.uploaded(&Bf16Dtype.encode_from_f32(&[0.1_f32; 8]))?,
        inv_freq: mem.uploaded(&inv_freq)?,
        imm_tails: mem.uploaded(&tail_bytes)?,
        def_tails: mem.uploaded(&tail_bytes)?,
        comp_pages: mem.allocated(128)?,
        page_tables: mem.uploaded(&page_table_bytes)?,
        slots: mem.uploaded(&0_u32.to_le_bytes())?,
        pt_offsets: mem.uploaded(&0_u32.to_le_bytes())?,
        starts: mem.uploaded(&0_u32.to_le_bytes())?,
        counts_all: mem.uploaded(&4_u32.to_le_bytes())?,
        counts_acc: mem.uploaded(&2_u32.to_le_bytes())?,
        past_lengths: mem.uploaded(&1_u32.to_le_bytes())?,
    })
}

fn free_qsa_tail_buffers(
    device: &CudaDevice,
    QsaTailTestBuffers {
        qk,
        k_norm,
        inv_freq,
        imm_tails,
        def_tails,
        comp_pages,
        page_tables,
        slots,
        pt_offsets,
        starts,
        counts_all,
        counts_acc,
        past_lengths,
    }: QsaTailTestBuffers,
) -> Result<(), Box<dyn Error>> {
    for alloc in [
        past_lengths,
        counts_acc,
        counts_all,
        starts,
        pt_offsets,
        slots,
        page_tables,
        comp_pages,
        def_tails,
        imm_tails,
        inv_freq,
        k_norm,
        qk,
    ] {
        device.free_memory(alloc)?;
    }
    Ok(())
}

struct QsaTailTestBuffers {
    qk: CudaDeviceAllocation,
    k_norm: CudaDeviceAllocation,
    inv_freq: CudaDeviceAllocation,
    imm_tails: CudaDeviceAllocation,
    def_tails: CudaDeviceAllocation,
    comp_pages: CudaDeviceAllocation,
    page_tables: CudaDeviceAllocation,
    slots: CudaDeviceAllocation,
    pt_offsets: CudaDeviceAllocation,
    starts: CudaDeviceAllocation,
    counts_all: CudaDeviceAllocation,
    counts_acc: CudaDeviceAllocation,
    past_lengths: CudaDeviceAllocation,
}

#[test]
fn deferred_qsa_tail_commit_with_partial_accept_matches_immediate_execution() {
    let kernels = KernelFamilies::load(CudaDevice::open_only_visible().unwrap()).unwrap();
    let device = kernels.device();
    let stream = CudaStream::new(device).unwrap();
    let mem = KernelCaseDeviceMemory { device };
    let buffers = allocate_qsa_tail_buffers(device).unwrap();

    let layer_qk_elems = 4_usize * 3 * 8;
    let layer_tail_elems = 3_usize * 8;

    for layer in 0_usize..2 {
        let qk_layer = buffers
            .qk
            .sub_region(layer * layer_qk_elems * 2, layer_qk_elems * 2)
            .unwrap();
        let imm_tail = buffers
            .imm_tails
            .sub_region(layer * layer_tail_elems * 2, layer_tail_elems * 2)
            .unwrap();
        let def_tail = buffers
            .def_tails
            .sub_region(layer * layer_tail_elems * 2, layer_tail_elems * 2)
            .unwrap();
        let base_compress = CompressIndexKeys {
            index_qk_rows: qk_layer,
            key_norm_weight: *buffers.k_norm,
            rotary_inv_freq: *buffers.inv_freq,
            epsilon: 1e-6_f64,
            compression_tail_states: imm_tail,
            compressed_key_pages: *buffers.comp_pages,
            page_tables: *buffers.page_tables,
            sequence_slots: *buffers.slots,
            sequence_page_table_offsets: *buffers.pt_offsets,
            sequence_token_starts: *buffers.starts,
            sequence_token_counts: *buffers.counts_acc,
            sequence_past_lengths: *buffers.past_lengths,
            indexer_query_head_count: NonZeroU32::new(2).unwrap(),
            indexer_head_dim: NonZeroU32::new(8).unwrap(),
            rotary_dim: NonZeroU32::new(4).unwrap(),
            compress_ratio: NonZeroU32::new(4).unwrap(),
            key_blocks_per_page: NonZeroU32::new(2).unwrap(),
            compressed_key_page_stride_elements: NonZeroU32::new(16).unwrap(),
            page_count: NonZeroU32::new(2).unwrap(),
            slot_count: NonZeroU32::MIN,
            sequence_count: NonZeroU32::MIN,
            total_token_count: NonZeroU32::new(4).unwrap(),
            defer_tail_update: false,
            kv_position_offset: 0,
        };
        for launch in [
            Qwen4SparseAttentionLaunch::CompressIndexKeys(base_compress),
            Qwen4SparseAttentionLaunch::CompressIndexKeys(CompressIndexKeys {
                compression_tail_states: def_tail,
                sequence_token_counts: *buffers.counts_all,
                defer_tail_update: true,
                ..base_compress
            }),
        ] {
            kernels
                .qwen4_sparse_attention()
                .launch_on_stream(device, &stream, &launch, DependentLaunch::AtCompletion)
                .unwrap();
        }
    }

    kernels
        .qwen4_sparse_attention()
        .launch_on_stream(
            device,
            &stream,
            &Qwen4SparseAttentionLaunch::CommitQsaTailHistory(CommitQsaTailHistory {
                saved_index_qk_rows: *buffers.qk,
                compression_tail_states: *buffers.def_tails,
                sequence_slots: *buffers.slots,
                sequence_token_starts: *buffers.starts,
                accepted_token_counts: *buffers.counts_acc,
                sequence_past_lengths: *buffers.past_lengths,
                indexer_query_head_count: NonZeroU32::new(2).unwrap(),
                indexer_head_dim: NonZeroU32::new(8).unwrap(),
                compress_ratio: NonZeroU32::new(4).unwrap(),
                qk_layer_stride_elements: u64::try_from(layer_qk_elems).unwrap(),
                tail_layer_stride_elements: u64::try_from(layer_tail_elems).unwrap(),
                slot_count: NonZeroU32::MIN,
                sequence_count: NonZeroU32::MIN,
                layer_count: NonZeroU32::new(2).unwrap(),
                total_token_count: NonZeroU32::new(4).unwrap(),
            }),
            DependentLaunch::AtCompletion,
        )
        .unwrap();
    stream.synchronize(device).unwrap();

    assert_eq!(
        mem.downloaded_bytes(&buffers.def_tails).unwrap(),
        mem.downloaded_bytes(&buffers.imm_tails).unwrap()
    );

    free_qsa_tail_buffers(device, buffers).unwrap();
    stream.destroy(device).unwrap();
    kernels.unload().unwrap().close().unwrap();
    assert!(CudaDevice::verify_only_visible_released().is_ok());
}
