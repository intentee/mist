use std::num::NonZeroU32;

use mist_cuda_dependent_launch::dependent_launch::DependentLaunch;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_stream::CudaStream;
use mist_cuda_qwen4_sparse_attention_kernels::attend_kv_ring_and_gate::AttendKvRingAndGate;
use mist_cuda_qwen4_sparse_attention_kernels::commit_qsa_tail_history::CommitQsaTailHistory;
use mist_cuda_qwen4_sparse_attention_kernels::compress_index_keys::CompressIndexKeys;
use mist_cuda_qwen4_sparse_attention_kernels::prepare_index_queries::PrepareIndexQueries;
use mist_cuda_qwen4_sparse_attention_kernels::prepare_qkv_and_write_kv_pages::PrepareQkvAndWriteKvPages;
use mist_cuda_qwen4_sparse_attention_kernels::prepare_qkv_and_write_kv_ring::PrepareQkvAndWriteKvRing;
use mist_cuda_qwen4_sparse_attention_kernels::qwen4_sparse_attention_buffer_argument::Qwen4SparseAttentionBufferArgument;
use mist_cuda_qwen4_sparse_attention_kernels::qwen4_sparse_attention_kernels::Qwen4SparseAttentionKernels;
use mist_cuda_qwen4_sparse_attention_kernels::qwen4_sparse_attention_kernels_error::Qwen4SparseAttentionKernelsError;
use mist_cuda_qwen4_sparse_attention_kernels::qwen4_sparse_attention_launch::Qwen4SparseAttentionLaunch;
use mist_cuda_qwen4_sparse_attention_kernels::score_and_select_key_blocks::ScoreAndSelectKeyBlocks;
use mist_cuda_qwen4_sparse_attention_kernels::sparse_attend_and_gate::SparseAttendAndGate;

fn nz(value: u32) -> NonZeroU32 {
    NonZeroU32::new(value).unwrap_or(NonZeroU32::MIN)
}

fn undersized_attention_launches(
    tiny: CudaDeviceRegion,
    big: CudaDeviceRegion,
) -> [Qwen4SparseAttentionLaunch; 4] {
    let [n2, n4, n8, n64] = [nz(2), nz(4), nz(8), nz(64)];
    [
        Qwen4SparseAttentionLaunch::PrepareQkvAndWriteKvPages(PrepareQkvAndWriteKvPages {
            query_gate_rows: tiny,
            raw_keys: big,
            raw_values: big,
            query_norm_weight: big,
            key_norm_weight: big,
            rotary_inv_freq: big,
            page_tables: big,
            token_page_table_offsets: big,
            token_positions: big,
            epsilon: 1e-6_f64,
            query_head_count: n4,
            kv_head_count: n2,
            head_dim: n8,
            rotary_dim: n4,
            tokens_per_page: n4,
            kv_page_stride_elements: n64,
            page_count: n2,
            token_count: n4,
            prepared_queries: big,
            attention_gate_rows: big,
            key_pages: big,
            value_pages: big,
            kv_position_offset: 0,
        }),
        Qwen4SparseAttentionLaunch::SparseAttendAndGate(SparseAttendAndGate {
            prepared_queries: tiny,
            attention_gate_rows: big,
            key_pages: big,
            value_pages: big,
            page_tables: big,
            token_page_table_offsets: big,
            token_positions: big,
            selected_key_block_counts: big,
            selected_key_block_indices: big,
            split_k_scratch: big,
            query_head_count: n4,
            kv_head_count: n2,
            head_dim: n8,
            compress_ratio: n4,
            key_block_budget: n2,
            tokens_per_page: n4,
            kv_page_stride_elements: n64,
            page_count: n2,
            token_count: n4,
            attention_output: big,
            kv_position_offset: 0,
        }),
        Qwen4SparseAttentionLaunch::PrepareQkvAndWriteKvRing(PrepareQkvAndWriteKvRing {
            query_gate_rows: tiny,
            raw_keys: big,
            raw_values: big,
            query_norm_weight: big,
            key_norm_weight: big,
            rotary_inv_freq: big,
            token_slots: big,
            token_positions: big,
            epsilon: 1e-6_f64,
            query_head_count: n4,
            kv_head_count: n2,
            head_dim: n8,
            rotary_dim: n4,
            slot_count: n2,
            ring_capacity: n8,
            token_count: n4,
            prepared_queries: big,
            attention_gate_rows: big,
            key_ring: big,
            value_ring: big,
            kv_position_offset: 0,
        }),
        Qwen4SparseAttentionLaunch::AttendKvRingAndGate(AttendKvRingAndGate {
            prepared_queries: tiny,
            attention_gate_rows: big,
            key_ring: big,
            value_ring: big,
            token_slots: big,
            token_positions: big,
            slot_min_valid_kv_positions: big,
            query_head_count: n4,
            kv_head_count: n2,
            head_dim: n8,
            slot_count: n2,
            ring_capacity: n8,
            effective_window: n4,
            token_count: n4,
            attention_output: big,
            kv_position_offset: 0,
        }),
    ]
}

fn undersized_launches(
    tiny: CudaDeviceRegion,
    big: CudaDeviceRegion,
) -> [Qwen4SparseAttentionLaunch; 8] {
    let [n1, n2, n4, n8, n16] = [nz(1), nz(2), nz(4), nz(8), nz(16)];
    let [prep, attend, prep_ring, attend_ring] = undersized_attention_launches(tiny, big);
    [
        Qwen4SparseAttentionLaunch::PrepareIndexQueries(PrepareIndexQueries {
            index_qk_rows: tiny,
            query_norm_weight: big,
            rotary_inv_freq: big,
            token_positions: big,
            epsilon: 1e-6_f64,
            indexer_query_head_count: n2,
            indexer_head_dim: n8,
            rotary_dim: n4,
            token_count: n4,
            prepared_indexer_queries: big,
        }),
        Qwen4SparseAttentionLaunch::CommitQsaTailHistory(CommitQsaTailHistory {
            saved_index_qk_rows: tiny,
            compression_tail_states: big,
            sequence_slots: big,
            sequence_token_starts: big,
            accepted_token_counts: big,
            sequence_past_lengths: big,
            indexer_query_head_count: n2,
            indexer_head_dim: n8,
            compress_ratio: n4,
            qk_layer_stride_elements: 0,
            tail_layer_stride_elements: 0,
            slot_count: n1,
            sequence_count: n1,
            layer_count: n1,
            total_token_count: n4,
        }),
        Qwen4SparseAttentionLaunch::CompressIndexKeys(CompressIndexKeys {
            index_qk_rows: tiny,
            key_norm_weight: big,
            rotary_inv_freq: big,
            epsilon: 1e-6_f64,
            compression_tail_states: big,
            compressed_key_pages: big,
            page_tables: big,
            sequence_slots: big,
            sequence_page_table_offsets: big,
            sequence_token_starts: big,
            sequence_token_counts: big,
            sequence_past_lengths: big,
            indexer_query_head_count: n2,
            indexer_head_dim: n8,
            rotary_dim: n4,
            compress_ratio: n4,
            key_blocks_per_page: n2,
            compressed_key_page_stride_elements: n16,
            page_count: n2,
            slot_count: n1,
            sequence_count: n1,
            total_token_count: n4,
            defer_tail_update: false,
            kv_position_offset: 0,
        }),
        Qwen4SparseAttentionLaunch::ScoreAndSelectKeyBlocks(ScoreAndSelectKeyBlocks {
            prepared_indexer_queries: tiny,
            compressed_key_pages: big,
            page_tables: big,
            token_page_table_offsets: big,
            token_positions: big,
            indexer_query_head_count: n2,
            indexer_head_dim: n8,
            compress_ratio: n4,
            key_block_budget: n2,
            key_blocks_per_page: n2,
            compressed_key_page_stride_elements: n16,
            page_count: n2,
            token_count: n4,
            selected_key_block_counts: big,
            selected_key_block_indices: big,
            kv_position_offset: 0,
        }),
        prep,
        attend,
        prep_ring,
        attend_ring,
    ]
}

fn bad_indexer_geometry_launches(big: CudaDeviceRegion) -> [Qwen4SparseAttentionLaunch; 5] {
    [
        Qwen4SparseAttentionLaunch::CommitQsaTailHistory(CommitQsaTailHistory {
            saved_index_qk_rows: big,
            compression_tail_states: big,
            sequence_slots: big,
            sequence_token_starts: big,
            accepted_token_counts: big,
            sequence_past_lengths: big,
            indexer_query_head_count: nz(2),
            indexer_head_dim: nz(8),
            compress_ratio: nz(1),
            qk_layer_stride_elements: 0,
            tail_layer_stride_elements: 0,
            slot_count: nz(1),
            sequence_count: nz(1),
            layer_count: nz(1),
            total_token_count: nz(4),
        }),
        Qwen4SparseAttentionLaunch::PrepareIndexQueries(PrepareIndexQueries {
            index_qk_rows: big,
            query_norm_weight: big,
            rotary_inv_freq: big,
            token_positions: big,
            epsilon: 1e-6_f64,
            indexer_query_head_count: nz(1024),
            indexer_head_dim: nz(8),
            rotary_dim: nz(4),
            token_count: nz(4),
            prepared_indexer_queries: big,
        }),
        Qwen4SparseAttentionLaunch::PrepareIndexQueries(PrepareIndexQueries {
            index_qk_rows: big,
            query_norm_weight: big,
            rotary_inv_freq: big,
            token_positions: big,
            epsilon: 1e-6_f64,
            indexer_query_head_count: nz(4),
            indexer_head_dim: nz(8),
            rotary_dim: nz(4),
            token_count: NonZeroU32::MAX,
            prepared_indexer_queries: big,
        }),
        Qwen4SparseAttentionLaunch::CompressIndexKeys(CompressIndexKeys {
            index_qk_rows: big,
            key_norm_weight: big,
            rotary_inv_freq: big,
            epsilon: 1e-6_f64,
            compression_tail_states: big,
            compressed_key_pages: big,
            page_tables: big,
            sequence_slots: big,
            sequence_page_table_offsets: big,
            sequence_token_starts: big,
            sequence_token_counts: big,
            sequence_past_lengths: big,
            indexer_query_head_count: nz(2),
            indexer_head_dim: nz(8),
            rotary_dim: nz(4),
            compress_ratio: nz(1),
            key_blocks_per_page: nz(2),
            compressed_key_page_stride_elements: nz(16),
            page_count: nz(2),
            slot_count: nz(1),
            sequence_count: nz(1),
            total_token_count: nz(4),
            defer_tail_update: false,
            kv_position_offset: 0,
        }),
        Qwen4SparseAttentionLaunch::ScoreAndSelectKeyBlocks(ScoreAndSelectKeyBlocks {
            prepared_indexer_queries: big,
            compressed_key_pages: big,
            page_tables: big,
            token_page_table_offsets: big,
            token_positions: big,
            indexer_query_head_count: nz(2),
            indexer_head_dim: nz(8),
            compress_ratio: nz(4),
            key_block_budget: nz(1024),
            key_blocks_per_page: nz(2),
            compressed_key_page_stride_elements: nz(16),
            page_count: nz(2),
            token_count: nz(4),
            selected_key_block_counts: big,
            selected_key_block_indices: big,
            kv_position_offset: 0,
        }),
    ]
}

fn bad_attention_geometry_launches(big: CudaDeviceRegion) -> [Qwen4SparseAttentionLaunch; 4] {
    [
        Qwen4SparseAttentionLaunch::PrepareQkvAndWriteKvPages(PrepareQkvAndWriteKvPages {
            query_gate_rows: big,
            raw_keys: big,
            raw_values: big,
            query_norm_weight: big,
            key_norm_weight: big,
            rotary_inv_freq: big,
            page_tables: big,
            token_page_table_offsets: big,
            token_positions: big,
            epsilon: 1e-6_f64,
            query_head_count: nz(4),
            kv_head_count: nz(2),
            head_dim: nz(1024),
            rotary_dim: nz(4),
            tokens_per_page: nz(4),
            kv_page_stride_elements: nz(64),
            page_count: nz(2),
            token_count: nz(4),
            prepared_queries: big,
            attention_gate_rows: big,
            key_pages: big,
            value_pages: big,
            kv_position_offset: 0,
        }),
        Qwen4SparseAttentionLaunch::SparseAttendAndGate(SparseAttendAndGate {
            prepared_queries: big,
            attention_gate_rows: big,
            key_pages: big,
            value_pages: big,
            page_tables: big,
            token_page_table_offsets: big,
            token_positions: big,
            selected_key_block_counts: big,
            selected_key_block_indices: big,
            split_k_scratch: big,
            query_head_count: nz(5),
            kv_head_count: nz(2),
            head_dim: nz(8),
            compress_ratio: nz(4),
            key_block_budget: nz(2),
            tokens_per_page: nz(4),
            kv_page_stride_elements: nz(64),
            page_count: nz(2),
            token_count: nz(4),
            attention_output: big,
            kv_position_offset: 0,
        }),
        Qwen4SparseAttentionLaunch::PrepareQkvAndWriteKvRing(PrepareQkvAndWriteKvRing {
            query_gate_rows: big,
            raw_keys: big,
            raw_values: big,
            query_norm_weight: big,
            key_norm_weight: big,
            rotary_inv_freq: big,
            token_slots: big,
            token_positions: big,
            epsilon: 1e-6_f64,
            query_head_count: nz(4),
            kv_head_count: nz(2),
            head_dim: nz(8),
            rotary_dim: nz(3),
            slot_count: nz(1),
            ring_capacity: nz(8),
            token_count: nz(4),
            prepared_queries: big,
            attention_gate_rows: big,
            key_ring: big,
            value_ring: big,
            kv_position_offset: 0,
        }),
        Qwen4SparseAttentionLaunch::AttendKvRingAndGate(AttendKvRingAndGate {
            prepared_queries: big,
            attention_gate_rows: big,
            key_ring: big,
            value_ring: big,
            token_slots: big,
            token_positions: big,
            slot_min_valid_kv_positions: big,
            query_head_count: nz(4),
            kv_head_count: nz(2),
            head_dim: nz(8),
            slot_count: nz(1),
            ring_capacity: nz(4),
            effective_window: nz(8),
            token_count: nz(4),
            attention_output: big,
            kv_position_offset: 0,
        }),
    ]
}

#[test]
fn qwen4_qsa_buffer_argument_names_and_undersized_buffers_are_rejected() {
    for argument in [
        Qwen4SparseAttentionBufferArgument::AttentionGateRows,
        Qwen4SparseAttentionBufferArgument::AttentionOutput,
        Qwen4SparseAttentionBufferArgument::CompressedKeyPages,
        Qwen4SparseAttentionBufferArgument::CompressionTailStates,
        Qwen4SparseAttentionBufferArgument::IndexQkRows,
        Qwen4SparseAttentionBufferArgument::IndexerKeyNormWeight,
        Qwen4SparseAttentionBufferArgument::IndexerQueryNormWeight,
        Qwen4SparseAttentionBufferArgument::KeyNormWeight,
        Qwen4SparseAttentionBufferArgument::KeyPages,
        Qwen4SparseAttentionBufferArgument::KeyRing,
        Qwen4SparseAttentionBufferArgument::PageTables,
        Qwen4SparseAttentionBufferArgument::PreparedIndexerQueries,
        Qwen4SparseAttentionBufferArgument::PreparedQueries,
        Qwen4SparseAttentionBufferArgument::QueryGateRows,
        Qwen4SparseAttentionBufferArgument::QueryNormWeight,
        Qwen4SparseAttentionBufferArgument::RawKeys,
        Qwen4SparseAttentionBufferArgument::RawValues,
        Qwen4SparseAttentionBufferArgument::RotaryInvFreq,
        Qwen4SparseAttentionBufferArgument::SelectedKeyBlockCounts,
        Qwen4SparseAttentionBufferArgument::SelectedKeyBlockIndices,
        Qwen4SparseAttentionBufferArgument::SequencePageTableOffsets,
        Qwen4SparseAttentionBufferArgument::SequencePastLengths,
        Qwen4SparseAttentionBufferArgument::SequenceSlots,
        Qwen4SparseAttentionBufferArgument::SequenceTokenCounts,
        Qwen4SparseAttentionBufferArgument::SequenceTokenStarts,
        Qwen4SparseAttentionBufferArgument::SlotMinValidKvPositions,
        Qwen4SparseAttentionBufferArgument::SplitKScratch,
        Qwen4SparseAttentionBufferArgument::TokenPageTableOffsets,
        Qwen4SparseAttentionBufferArgument::TokenPositions,
        Qwen4SparseAttentionBufferArgument::TokenSlots,
        Qwen4SparseAttentionBufferArgument::ValuePages,
        Qwen4SparseAttentionBufferArgument::ValueRing,
    ] {
        assert_ne!(argument.to_string(), "");
    }

    let device = CudaDevice::open_only_visible().unwrap();
    let stream = CudaStream::new(&device).unwrap();
    let kernels = Qwen4SparseAttentionKernels::load(&device).unwrap();
    let tiny = device.allocate_memory(2).unwrap();
    let big = device.allocate_memory(4096).unwrap();

    for launch in undersized_launches(*tiny, *big) {
        assert!(matches!(
            kernels.launch_on_stream(&device, &stream, &launch, DependentLaunch::AtCompletion),
            Err(Qwen4SparseAttentionKernelsError::BufferArgumentRejected(_))
        ));
    }
    for launch in bad_indexer_geometry_launches(*big)
        .into_iter()
        .chain(bad_attention_geometry_launches(*big))
    {
        assert!(matches!(
            kernels.launch_on_stream(&device, &stream, &launch, DependentLaunch::AtCompletion),
            Err(Qwen4SparseAttentionKernelsError::GeometryUnsupported { .. })
        ));
    }

    device.free_memory(big).unwrap();
    device.free_memory(tiny).unwrap();
    stream.destroy(&device).unwrap();
    kernels.unload(&device).unwrap();
    device.close().unwrap();
    assert!(CudaDevice::verify_only_visible_released().is_ok());
}
