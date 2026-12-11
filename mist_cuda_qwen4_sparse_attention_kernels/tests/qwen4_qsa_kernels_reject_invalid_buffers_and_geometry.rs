use std::num::NonZeroU32;

use mist_batch_dimension_expressions::dependent_launch::DependentLaunch;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_stream::CudaStream;
use mist_cuda_qwen4_sparse_attention_kernels::qsa_compress_index_keys::QsaCompressIndexKeys;
use mist_cuda_qwen4_sparse_attention_kernels::qsa_prep_qkv_and_write_kv_pages::QsaPrepQkvAndWriteKvPages;
use mist_cuda_qwen4_sparse_attention_kernels::qsa_prepare_index_queries::QsaPrepareIndexQueries;
use mist_cuda_qwen4_sparse_attention_kernels::qsa_score_and_select_groups::QsaScoreAndSelectGroups;
use mist_cuda_qwen4_sparse_attention_kernels::qsa_sparse_attend_and_gate::QsaSparseAttendAndGate;
use mist_cuda_qwen4_sparse_attention_kernels::qwen4_sparse_attention_buffer_argument::Qwen4SparseAttentionBufferArgument;
use mist_cuda_qwen4_sparse_attention_kernels::qwen4_sparse_attention_kernels::Qwen4SparseAttentionKernels;
use mist_cuda_qwen4_sparse_attention_kernels::qwen4_sparse_attention_kernels_error::Qwen4SparseAttentionKernelsError;
use mist_cuda_qwen4_sparse_attention_kernels::qwen4_sparse_attention_launch::Qwen4SparseAttentionLaunch;

fn nz(value: u32) -> NonZeroU32 {
    NonZeroU32::new(value).unwrap_or(NonZeroU32::MIN)
}

fn undersized_launches(
    tiny: CudaDeviceRegion,
    big: CudaDeviceRegion,
) -> [Qwen4SparseAttentionLaunch; 5] {
    [
        Qwen4SparseAttentionLaunch::PrepareIndexQueries(QsaPrepareIndexQueries {
            index_qk_rows: tiny,
            q_norm_weight: big,
            rotary_inv_freq: big,
            token_positions: big,
            epsilon: 1e-6_f64,
            index_n_heads: nz(2),
            index_head_dim: nz(8),
            rotary_dim: nz(4),
            token_count: nz(4),
            indexed_queries: big,
        }),
        Qwen4SparseAttentionLaunch::CompressIndexKeys(QsaCompressIndexKeys {
            index_qk_rows: tiny,
            k_norm_weight: big,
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
            index_n_heads: nz(2),
            index_head_dim: nz(8),
            rotary_dim: nz(4),
            compress_ratio: nz(4),
            groups_per_page: nz(2),
            page_count: nz(2),
            slot_count: nz(1),
            sequence_count: nz(1),
            total_token_count: nz(4),
        }),
        Qwen4SparseAttentionLaunch::ScoreAndSelectGroups(QsaScoreAndSelectGroups {
            indexed_queries: tiny,
            compressed_key_pages: big,
            page_tables: big,
            token_page_table_offsets: big,
            token_positions: big,
            index_n_heads: nz(2),
            index_head_dim: nz(8),
            compress_ratio: nz(4),
            group_budget: nz(2),
            groups_per_page: nz(2),
            page_count: nz(2),
            token_count: nz(4),
            selected_group_counts: big,
            selected_group_indices: big,
        }),
        Qwen4SparseAttentionLaunch::PrepQkvAndWriteKvPages(QsaPrepQkvAndWriteKvPages {
            q_gate_rows: tiny,
            raw_keys: big,
            raw_values: big,
            q_norm_weight: big,
            k_norm_weight: big,
            rotary_inv_freq: big,
            page_tables: big,
            token_page_table_offsets: big,
            token_positions: big,
            epsilon: 1e-6_f64,
            query_head_count: nz(4),
            kv_head_count: nz(2),
            head_dim: nz(8),
            rotary_dim: nz(4),
            tokens_per_page: nz(4),
            page_count: nz(2),
            token_count: nz(4),
            prepared_queries: big,
            gate_output: big,
            key_pages: big,
            value_pages: big,
        }),
        Qwen4SparseAttentionLaunch::SparseAttendAndGate(QsaSparseAttendAndGate {
            prepared_queries: tiny,
            gate_rows: big,
            key_pages: big,
            value_pages: big,
            page_tables: big,
            token_page_table_offsets: big,
            token_positions: big,
            selected_group_counts: big,
            selected_group_indices: big,
            query_head_count: nz(4),
            kv_head_count: nz(2),
            head_dim: nz(8),
            compress_ratio: nz(4),
            group_budget: nz(2),
            tokens_per_page: nz(4),
            page_count: nz(2),
            token_count: nz(4),
            attention_output: big,
        }),
    ]
}

fn bad_indexer_geometry_launches(big: CudaDeviceRegion) -> [Qwen4SparseAttentionLaunch; 4] {
    [
        Qwen4SparseAttentionLaunch::PrepareIndexQueries(QsaPrepareIndexQueries {
            index_qk_rows: big,
            q_norm_weight: big,
            rotary_inv_freq: big,
            token_positions: big,
            epsilon: 1e-6_f64,
            index_n_heads: nz(1024),
            index_head_dim: nz(8),
            rotary_dim: nz(4),
            token_count: nz(4),
            indexed_queries: big,
        }),
        Qwen4SparseAttentionLaunch::PrepareIndexQueries(QsaPrepareIndexQueries {
            index_qk_rows: big,
            q_norm_weight: big,
            rotary_inv_freq: big,
            token_positions: big,
            epsilon: 1e-6_f64,
            index_n_heads: nz(4),
            index_head_dim: nz(8),
            rotary_dim: nz(4),
            token_count: NonZeroU32::MAX,
            indexed_queries: big,
        }),
        Qwen4SparseAttentionLaunch::CompressIndexKeys(QsaCompressIndexKeys {
            index_qk_rows: big,
            k_norm_weight: big,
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
            index_n_heads: nz(2),
            index_head_dim: nz(8),
            rotary_dim: nz(4),
            compress_ratio: nz(1),
            groups_per_page: nz(2),
            page_count: nz(2),
            slot_count: nz(1),
            sequence_count: nz(1),
            total_token_count: nz(4),
        }),
        Qwen4SparseAttentionLaunch::ScoreAndSelectGroups(QsaScoreAndSelectGroups {
            indexed_queries: big,
            compressed_key_pages: big,
            page_tables: big,
            token_page_table_offsets: big,
            token_positions: big,
            index_n_heads: nz(2),
            index_head_dim: nz(8),
            compress_ratio: nz(4),
            group_budget: nz(1024),
            groups_per_page: nz(2),
            page_count: nz(2),
            token_count: nz(4),
            selected_group_counts: big,
            selected_group_indices: big,
        }),
    ]
}

fn bad_attention_geometry_launches(big: CudaDeviceRegion) -> [Qwen4SparseAttentionLaunch; 2] {
    [
        Qwen4SparseAttentionLaunch::PrepQkvAndWriteKvPages(QsaPrepQkvAndWriteKvPages {
            q_gate_rows: big,
            raw_keys: big,
            raw_values: big,
            q_norm_weight: big,
            k_norm_weight: big,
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
            page_count: nz(2),
            token_count: nz(4),
            prepared_queries: big,
            gate_output: big,
            key_pages: big,
            value_pages: big,
        }),
        Qwen4SparseAttentionLaunch::SparseAttendAndGate(QsaSparseAttendAndGate {
            prepared_queries: big,
            gate_rows: big,
            key_pages: big,
            value_pages: big,
            page_tables: big,
            token_page_table_offsets: big,
            token_positions: big,
            selected_group_counts: big,
            selected_group_indices: big,
            query_head_count: nz(5),
            kv_head_count: nz(2),
            head_dim: nz(8),
            compress_ratio: nz(4),
            group_budget: nz(2),
            tokens_per_page: nz(4),
            page_count: nz(2),
            token_count: nz(4),
            attention_output: big,
        }),
    ]
}

#[test]
fn qwen4_qsa_buffer_argument_names_and_undersized_buffers_are_rejected() {
    for argument in [
        Qwen4SparseAttentionBufferArgument::IndexQkRows,
        Qwen4SparseAttentionBufferArgument::QueryNormWeight,
        Qwen4SparseAttentionBufferArgument::KeyNormWeight,
        Qwen4SparseAttentionBufferArgument::RotaryInvFreq,
        Qwen4SparseAttentionBufferArgument::TokenPositions,
        Qwen4SparseAttentionBufferArgument::IndexedQueries,
        Qwen4SparseAttentionBufferArgument::CompressionTailStates,
        Qwen4SparseAttentionBufferArgument::CompressedKeyPages,
        Qwen4SparseAttentionBufferArgument::PageTables,
        Qwen4SparseAttentionBufferArgument::SequenceSlots,
        Qwen4SparseAttentionBufferArgument::SequencePageTableOffsets,
        Qwen4SparseAttentionBufferArgument::SequenceTokenStarts,
        Qwen4SparseAttentionBufferArgument::SequenceTokenCounts,
        Qwen4SparseAttentionBufferArgument::SequencePastLengths,
        Qwen4SparseAttentionBufferArgument::TokenPageTableOffsets,
        Qwen4SparseAttentionBufferArgument::SelectedGroupCounts,
        Qwen4SparseAttentionBufferArgument::SelectedGroupIndices,
        Qwen4SparseAttentionBufferArgument::QueryGateRows,
        Qwen4SparseAttentionBufferArgument::RawKeys,
        Qwen4SparseAttentionBufferArgument::RawValues,
        Qwen4SparseAttentionBufferArgument::PreparedQueries,
        Qwen4SparseAttentionBufferArgument::GateOutput,
        Qwen4SparseAttentionBufferArgument::KeyPages,
        Qwen4SparseAttentionBufferArgument::ValuePages,
        Qwen4SparseAttentionBufferArgument::AttentionOutput,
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
