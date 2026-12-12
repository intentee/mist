use std::num::NonZeroU32;

use mist_backend_qwen4_cuda::qwen4_model_dimensions::Qwen4ModelDimensions;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_device_allocation::CudaDeviceAllocation;
use mist_cuda_gated_delta_rule_kernels::delta_rule_chunk_coefficients::DeltaRuleChunkCoefficients;
use mist_cuda_gated_delta_rule_kernels::mid_segment_snapshot_saves::MidSegmentSnapshotSaves;
use mist_cuda_qwen4_sparse_attention_kernels::constants::{
    QWEN4_SPARSE_ATTENTION_GQA8_SPLIT_K, QWEN4_SPARSE_ATTENTION_GQA8_SPLIT_K_STRIDE_ELEMENTS,
};
use mist_cuda_routed_experts_kernels::constants::MULTI_BLOCK_EXPERT_GROUPING_MAX_BLOCKS;
use mist_cuda_routed_experts_kernels::expert_routing::ExpertRouting;
use mist_delta_rule_token_gate::delta_rule_token_gate::DeltaRuleTokenGate;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_dtype_i64::i64_dtype::I64Dtype;
use mist_qwen4_checkpoint_schema::constants::PLE_NGRAM_HEAD_COUNT;
use mist_qwen4_ngram_hash::qwen4_ngram_hash_parameters::Qwen4NgramHashParameters;
use mist_safetensors_checkpoint::located_tensor::LocatedTensor;
use mist_safetensors_checkpoint::tensor_byte_range::TensorByteRange;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_segment_chunk::segment_chunk::SegmentChunk;

use crate::bf16_reference_fixture_error::Bf16ReferenceFixtureError;

const ARENA_ALIGNMENT: usize = 256;

struct CarvedLayerArenas {
    weights: LayerWeightRegions,
    state: SequenceStateRegions,
    ws: WorkspaceRegions,
}

#[derive(Clone, Copy)]
struct PackedSlice {
    offset: usize,
    byte_count: usize,
}

struct ArenaPacker {
    cursor: usize,
}

impl ArenaPacker {
    const fn new() -> Self {
        Self { cursor: 0 }
    }

    fn carve(
        arena: &CudaDeviceRegion,
        PackedSlice { offset, byte_count }: PackedSlice,
    ) -> Result<CudaDeviceRegion, Bf16ReferenceFixtureError> {
        arena
            .sub_region(offset, byte_count)
            .map_err(Bf16ReferenceFixtureError::CudaDeviceRegion)
    }

    fn reserve(&mut self, dims: &[u32], elem_bytes: usize) -> PackedSlice {
        let byte_count = dims
            .iter()
            .fold(elem_bytes, |acc, &dim| acc.saturating_mul(dim as usize));
        let offset = self.cursor;
        let aligned = byte_count
            .max(1)
            .checked_next_multiple_of(ARENA_ALIGNMENT)
            .unwrap_or_else(|| byte_count.max(1));
        self.cursor = self.cursor.saturating_add(aligned);
        PackedSlice { offset, byte_count }
    }
}

struct PlannedLayerWeights {
    vocab_matrix: PackedSlice,
    rotary_inv_freq_f32: PackedSlice,
    hc_norm: PackedSlice,
    hc_down: PackedSlice,
    hc_up: PackedSlice,
    hc_inject: PackedSlice,
    gdn_decay_rates_f64: PackedSlice,
    gdn_dt_biases_f64: PackedSlice,
    gdn_conv1d_f32: PackedSlice,
    gdn_in_proj_qkv: PackedSlice,
    gdn_in_proj_z: PackedSlice,
    gdn_in_proj_a: PackedSlice,
    gdn_in_proj_b: PackedSlice,
    gdn_norm_f32: PackedSlice,
    gdn_out_proj: PackedSlice,
    qsa_q_proj: PackedSlice,
    qsa_k_proj: PackedSlice,
    qsa_v_proj: PackedSlice,
    qsa_o_proj: PackedSlice,
    qsa_q_norm: PackedSlice,
    qsa_k_norm: PackedSlice,
    qsa_indexer_qk_proj: PackedSlice,
    qsa_indexer_q_norm: PackedSlice,
    qsa_indexer_k_norm: PackedSlice,
    ple_conv1d: PackedSlice,
    ple_key_proj: PackedSlice,
    ple_value_proj: PackedSlice,
    ple_norm_conv: PackedSlice,
    ple_norm_key: PackedSlice,
    ple_norm_query: PackedSlice,
    moe_router_gate: PackedSlice,
    moe_shared_gate_proj: PackedSlice,
    moe_shared_up_proj: PackedSlice,
    moe_shared_down_proj: PackedSlice,
    moe_shared_expert_gate: PackedSlice,
    moe_experts_gate_up_proj: PackedSlice,
    moe_experts_down_proj: PackedSlice,
}

impl PlannedLayerWeights {
    fn reserve(packer: &mut ArenaPacker, dims: &Qwen4ModelDimensions) -> Self {
        let hidden = dims.hidden_size.get();
        let vocab = dims.vocabulary_size.get();
        let hc_w = dims.hyper_width();
        let hc_low = dims.hyper_connection_low_rank.get();
        let hc_streams = dims.hyper_connection_stream_count.get();
        let gdn_qkv_w = dims.gdn_qkv_width();
        let gdn_val_w = dims.gdn_value_width();
        let gdn_v_heads = dims.linear_attention_value_head_count.get();
        let gdn_v_dim = dims.linear_attention_value_head_dim.get();
        let gdn_conv_k = dims.linear_attention_conv_kernel_size.get();
        let qsa_q_w = dims.qsa_query_width();
        let qsa_kv_w = dims.qsa_kv_width();
        let qsa_head_dim = dims.full_attention_head_dim.get();
        let qsa_idx_qk_w = dims.qsa_indexer_qk_width();
        let qsa_idx_dim = dims.indexer_head_dim.get();
        let ple_dim = dims.ple_embedding_dim.get();
        let experts = dims.routed_expert_count.get();
        let routed_inter = dims.routed_expert_intermediate_size.get();
        let shared_inter = dims.shared_expert_intermediate_size.get();

        Self {
            vocab_matrix: packer.reserve(&[vocab, hidden], 2),
            rotary_inv_freq_f32: packer.reserve(&[dims.full_attention_rotary_dim.get() / 2], 4),
            hc_norm: packer.reserve(&[hc_w], 2),
            hc_down: packer.reserve(&[hc_low, hc_w], 2),
            hc_up: packer.reserve(&[hc_w, hc_low], 2),
            hc_inject: packer.reserve(&[hc_streams, hc_w], 2),
            gdn_decay_rates_f64: packer.reserve(&[gdn_v_heads], 8),
            gdn_dt_biases_f64: packer.reserve(&[gdn_v_heads], 8),
            gdn_conv1d_f32: packer.reserve(&[gdn_qkv_w, gdn_conv_k], 4),
            gdn_in_proj_qkv: packer.reserve(&[gdn_qkv_w, hidden], 2),
            gdn_in_proj_z: packer.reserve(&[gdn_val_w, hidden], 2),
            gdn_in_proj_a: packer.reserve(&[gdn_v_heads, hidden], 2),
            gdn_in_proj_b: packer.reserve(&[gdn_v_heads, hidden], 2),
            gdn_norm_f32: packer.reserve(&[gdn_v_dim], 4),
            gdn_out_proj: packer.reserve(&[hidden, gdn_val_w], 2),
            qsa_q_proj: packer.reserve(&[qsa_q_w.saturating_mul(2), hidden], 2),
            qsa_k_proj: packer.reserve(&[qsa_kv_w, hidden], 2),
            qsa_v_proj: packer.reserve(&[qsa_kv_w, hidden], 2),
            qsa_o_proj: packer.reserve(&[hidden, qsa_q_w], 2),
            qsa_q_norm: packer.reserve(&[qsa_head_dim], 2),
            qsa_k_norm: packer.reserve(&[qsa_head_dim], 2),
            qsa_indexer_qk_proj: packer.reserve(&[qsa_idx_qk_w, hidden], 2),
            qsa_indexer_q_norm: packer.reserve(&[qsa_idx_dim], 2),
            qsa_indexer_k_norm: packer.reserve(&[qsa_idx_dim], 2),
            ple_conv1d: packer.reserve(&[hc_w, dims.ple_conv_kernel_size.get()], 2),
            ple_key_proj: packer.reserve(&[hc_w, ple_dim], 2),
            ple_value_proj: packer.reserve(&[hidden, ple_dim], 2),
            ple_norm_conv: packer.reserve(&[hc_w], 2),
            ple_norm_key: packer.reserve(&[hc_w], 2),
            ple_norm_query: packer.reserve(&[hc_w], 2),
            moe_router_gate: packer.reserve(&[experts, hidden], 2),
            moe_shared_gate_proj: packer.reserve(&[shared_inter, hidden], 2),
            moe_shared_up_proj: packer.reserve(&[shared_inter, hidden], 2),
            moe_shared_down_proj: packer.reserve(&[hidden, shared_inter], 2),
            moe_shared_expert_gate: packer.reserve(&[1, hidden], 2),
            moe_experts_gate_up_proj: packer
                .reserve(&[experts, routed_inter.saturating_mul(2), hidden], 2),
            moe_experts_down_proj: packer.reserve(&[experts, hidden, routed_inter], 2),
        }
    }

    fn carve(
        &self,
        arena: &CudaDeviceRegion,
    ) -> Result<LayerWeightRegions, Bf16ReferenceFixtureError> {
        Ok(LayerWeightRegions {
            vocab_matrix: ArenaPacker::carve(arena, self.vocab_matrix)?,
            rotary_inv_freq_f32: ArenaPacker::carve(arena, self.rotary_inv_freq_f32)?,
            hc_norm: ArenaPacker::carve(arena, self.hc_norm)?,
            hc_down: ArenaPacker::carve(arena, self.hc_down)?,
            hc_up: ArenaPacker::carve(arena, self.hc_up)?,
            hc_inject: ArenaPacker::carve(arena, self.hc_inject)?,
            gdn_decay_rates_f64: ArenaPacker::carve(arena, self.gdn_decay_rates_f64)?,
            gdn_dt_biases_f64: ArenaPacker::carve(arena, self.gdn_dt_biases_f64)?,
            gdn_conv1d_f32: ArenaPacker::carve(arena, self.gdn_conv1d_f32)?,
            gdn_in_proj_qkv: ArenaPacker::carve(arena, self.gdn_in_proj_qkv)?,
            gdn_in_proj_z: ArenaPacker::carve(arena, self.gdn_in_proj_z)?,
            gdn_in_proj_a: ArenaPacker::carve(arena, self.gdn_in_proj_a)?,
            gdn_in_proj_b: ArenaPacker::carve(arena, self.gdn_in_proj_b)?,
            gdn_norm_f32: ArenaPacker::carve(arena, self.gdn_norm_f32)?,
            gdn_out_proj: ArenaPacker::carve(arena, self.gdn_out_proj)?,
            qsa_q_proj: ArenaPacker::carve(arena, self.qsa_q_proj)?,
            qsa_k_proj: ArenaPacker::carve(arena, self.qsa_k_proj)?,
            qsa_v_proj: ArenaPacker::carve(arena, self.qsa_v_proj)?,
            qsa_o_proj: ArenaPacker::carve(arena, self.qsa_o_proj)?,
            qsa_q_norm: ArenaPacker::carve(arena, self.qsa_q_norm)?,
            qsa_k_norm: ArenaPacker::carve(arena, self.qsa_k_norm)?,
            qsa_indexer_qk_proj: ArenaPacker::carve(arena, self.qsa_indexer_qk_proj)?,
            qsa_indexer_q_norm: ArenaPacker::carve(arena, self.qsa_indexer_q_norm)?,
            qsa_indexer_k_norm: ArenaPacker::carve(arena, self.qsa_indexer_k_norm)?,
            ple_conv1d: ArenaPacker::carve(arena, self.ple_conv1d)?,
            ple_key_proj: ArenaPacker::carve(arena, self.ple_key_proj)?,
            ple_value_proj: ArenaPacker::carve(arena, self.ple_value_proj)?,
            ple_norm_conv: ArenaPacker::carve(arena, self.ple_norm_conv)?,
            ple_norm_key: ArenaPacker::carve(arena, self.ple_norm_key)?,
            ple_norm_query: ArenaPacker::carve(arena, self.ple_norm_query)?,
            moe_router_gate: ArenaPacker::carve(arena, self.moe_router_gate)?,
            moe_shared_gate_proj: ArenaPacker::carve(arena, self.moe_shared_gate_proj)?,
            moe_shared_up_proj: ArenaPacker::carve(arena, self.moe_shared_up_proj)?,
            moe_shared_down_proj: ArenaPacker::carve(arena, self.moe_shared_down_proj)?,
            moe_shared_expert_gate: ArenaPacker::carve(arena, self.moe_shared_expert_gate)?,
            moe_experts_gate_up_proj: ArenaPacker::carve(arena, self.moe_experts_gate_up_proj)?,
            moe_experts_down_proj: ArenaPacker::carve(arena, self.moe_experts_down_proj)?,
        })
    }
}

struct PlannedStateAndMetadata {
    token_ids: PackedSlice,
    token_positions: PackedSlice,
    token_page_table_offsets: PackedSlice,
    page_tables: PackedSlice,
    sequence_slots: PackedSlice,
    sequence_token_starts: PackedSlice,
    sequence_token_counts: PackedSlice,
    sequence_past_lengths: PackedSlice,
    sequence_page_table_offsets: PackedSlice,
    conv_token_chunks: PackedSlice,
    delta_rule_chunks: PackedSlice,
    readout_row_indices: PackedSlice,
    empty_snap_starts: PackedSlice,
    empty_snap_counts: PackedSlice,
    empty_snap_tokens: PackedSlice,
    empty_snap_frags: PackedSlice,
    gdn_state_pool: PackedSlice,
    gdn_fragment_addresses: PackedSlice,
    gdn_slot_bytes: usize,
    gdn_frag_offsets: Vec<usize>,
    gdn_fragments_per_slot: NonZeroU32,
    gdn_first_value_head: u32,
    gdn_first_open_chunk_rows: u32,
    gdn_first_open_chunk_keys: u32,
    ple_conv_states: PackedSlice,
    qsa_key_pages: PackedSlice,
    qsa_value_pages: PackedSlice,
    qsa_compressed_key_pages: PackedSlice,
    qsa_tail_states: PackedSlice,
}

impl PlannedStateAndMetadata {
    fn reserve(
        packer: &mut ArenaPacker,
        dims: &Qwen4ModelDimensions,
        tokens: u32,
        seqs: u32,
        pages: u32,
        max_chunks: u32,
    ) -> Self {
        let gdn_qkv_w = dims.gdn_qkv_width();
        let value_head_count = dims.linear_attention_value_head_count.get();
        let key_head_count = dims.linear_attention_key_head_count.get();
        let key_head_dim = dims.linear_attention_key_head_dim.get();
        let value_head_dim = dims.linear_attention_value_head_dim.get();
        let gdn_conv_k = dims.linear_attention_conv_kernel_size.get();
        let gdn_chunk = DeltaRuleChunkCoefficients::tokens_per_chunk().get();
        let qsa_kv_heads = dims.full_attention_kv_head_count.get();
        let qsa_head_dim = dims.full_attention_head_dim.get();
        let qsa_idx_dim = dims.indexer_head_dim.get();
        let key_blocks_per_page = TOKENS_PER_KV_PAGE
            .checked_div(dims.indexer_compress_ratio.get())
            .filter(|&count| count > 0)
            .unwrap_or(1);

        let mut slot_packer = ArenaPacker::new();
        let mut gdn_frag_offsets = Vec::new();
        gdn_frag_offsets.push(
            slot_packer
                .reserve(&[gdn_conv_k.saturating_sub(1), gdn_qkv_w], 4)
                .offset,
        );
        let gdn_first_value_head = u32::try_from(gdn_frag_offsets.len()).unwrap_or(1);
        for _ in 0..value_head_count {
            gdn_frag_offsets.push(
                slot_packer
                    .reserve(&[key_head_dim, value_head_dim], 4)
                    .offset,
            );
        }
        let gdn_first_open_chunk_rows = u32::try_from(gdn_frag_offsets.len()).unwrap_or(1);
        let open_rows_elems = gdn_chunk
            .saturating_mul(value_head_dim)
            .saturating_add(gdn_chunk)
            .saturating_add(gdn_chunk.saturating_mul(gdn_chunk));
        for _ in 0..value_head_count {
            gdn_frag_offsets.push(slot_packer.reserve(&[open_rows_elems], 4).offset);
        }
        let gdn_first_open_chunk_keys = u32::try_from(gdn_frag_offsets.len()).unwrap_or(1);
        for _ in 0..key_head_count {
            gdn_frag_offsets.push(slot_packer.reserve(&[gdn_chunk, key_head_dim], 2).offset);
        }
        let gdn_slot_bytes = slot_packer.cursor;
        let gdn_fragments_per_slot =
            NonZeroU32::new(u32::try_from(gdn_frag_offsets.len()).unwrap_or(1))
                .unwrap_or(NonZeroU32::MIN);

        Self {
            token_ids: packer.reserve(&[tokens], 4),
            token_positions: packer.reserve(&[tokens], 4),
            token_page_table_offsets: packer.reserve(&[tokens], 4),
            page_tables: packer.reserve(&[pages], 4),
            sequence_slots: packer.reserve(&[seqs], 4),
            sequence_token_starts: packer.reserve(&[seqs], 4),
            sequence_token_counts: packer.reserve(&[seqs], 4),
            sequence_past_lengths: packer.reserve(&[seqs], 4),
            sequence_page_table_offsets: packer.reserve(&[seqs], 4),
            conv_token_chunks: packer.reserve(&[max_chunks], size_of::<SegmentChunk>()),
            delta_rule_chunks: packer.reserve(&[max_chunks], size_of::<SegmentChunk>()),
            readout_row_indices: packer.reserve(&[seqs], 4),
            empty_snap_starts: packer.reserve(&[seqs], 4),
            empty_snap_counts: packer.reserve(&[seqs], 4),
            empty_snap_tokens: packer.reserve(&[1], 4),
            empty_snap_frags: packer.reserve(&[gdn_fragments_per_slot.get()], 8),
            gdn_state_pool: packer.reserve(&[seqs], gdn_slot_bytes),
            gdn_fragment_addresses: packer.reserve(&[seqs, gdn_fragments_per_slot.get()], 8),
            gdn_slot_bytes,
            gdn_frag_offsets,
            gdn_fragments_per_slot,
            gdn_first_value_head,
            gdn_first_open_chunk_rows,
            gdn_first_open_chunk_keys,
            ple_conv_states: packer
                .reserve(&[seqs, dims.ple_conv_state_length(), dims.hyper_width()], 2),
            qsa_key_pages: packer
                .reserve(&[pages, qsa_kv_heads, TOKENS_PER_KV_PAGE, qsa_head_dim], 2),
            qsa_value_pages: packer
                .reserve(&[pages, qsa_kv_heads, TOKENS_PER_KV_PAGE, qsa_head_dim], 2),
            qsa_compressed_key_pages: packer.reserve(&[pages, key_blocks_per_page, qsa_idx_dim], 2),
            qsa_tail_states: packer.reserve(
                &[
                    seqs,
                    dims.indexer_compress_ratio.get().saturating_sub(1),
                    qsa_idx_dim,
                ],
                2,
            ),
        }
    }

    fn carve(
        &self,
        arena: &CudaDeviceRegion,
        kv_page_count: NonZeroU32,
    ) -> Result<SequenceStateRegions, Bf16ReferenceFixtureError> {
        Ok(SequenceStateRegions {
            token_ids: ArenaPacker::carve(arena, self.token_ids)?,
            token_positions: ArenaPacker::carve(arena, self.token_positions)?,
            token_page_table_offsets: ArenaPacker::carve(arena, self.token_page_table_offsets)?,
            page_tables: ArenaPacker::carve(arena, self.page_tables)?,
            sequence_slots: ArenaPacker::carve(arena, self.sequence_slots)?,
            sequence_token_starts: ArenaPacker::carve(arena, self.sequence_token_starts)?,
            sequence_token_counts: ArenaPacker::carve(arena, self.sequence_token_counts)?,
            sequence_past_lengths: ArenaPacker::carve(arena, self.sequence_past_lengths)?,
            sequence_page_table_offsets: ArenaPacker::carve(
                arena,
                self.sequence_page_table_offsets,
            )?,
            conv_token_chunks: ArenaPacker::carve(arena, self.conv_token_chunks)?,
            delta_rule_chunks: ArenaPacker::carve(arena, self.delta_rule_chunks)?,
            readout_row_indices: ArenaPacker::carve(arena, self.readout_row_indices)?,
            empty_mid_segment_saves: MidSegmentSnapshotSaves {
                sequence_snapshot_starts: ArenaPacker::carve(arena, self.empty_snap_starts)?,
                sequence_snapshot_counts: ArenaPacker::carve(arena, self.empty_snap_counts)?,
                snapshot_token_counts_in_segment: ArenaPacker::carve(
                    arena,
                    self.empty_snap_tokens,
                )?,
                fragment_addresses: ArenaPacker::carve(arena, self.empty_snap_frags)?,
                snapshot_capacity: NonZeroU32::MIN,
            },
            gdn_state_pool: ArenaPacker::carve(arena, self.gdn_state_pool)?,
            gdn_fragment_addresses: ArenaPacker::carve(arena, self.gdn_fragment_addresses)?,
            gdn_fragments_per_slot: self.gdn_fragments_per_slot,
            gdn_first_value_head: self.gdn_first_value_head,
            gdn_first_open_chunk_rows: self.gdn_first_open_chunk_rows,
            gdn_first_open_chunk_keys: self.gdn_first_open_chunk_keys,
            ple_conv_states: ArenaPacker::carve(arena, self.ple_conv_states)?,
            qsa_key_pages: ArenaPacker::carve(arena, self.qsa_key_pages)?,
            qsa_value_pages: ArenaPacker::carve(arena, self.qsa_value_pages)?,
            qsa_compressed_key_pages: ArenaPacker::carve(arena, self.qsa_compressed_key_pages)?,
            qsa_tail_states: ArenaPacker::carve(arena, self.qsa_tail_states)?,
            kv_page_count,
        })
    }
}

struct PlannedWorkspace {
    embedded_rows: PackedSlice,
    hyper_states: PackedSlice,
    hyper_normed: PackedSlice,
    ws_hc_silu: PackedSlice,
    block_input: PackedSlice,
    block_output: PackedSlice,
    ple_embeddings: PackedSlice,
    ple_keys: PackedSlice,
    ple_values: PackedSlice,
    ple_keys_normed: PackedSlice,
    ple_queries_normed: PackedSlice,
    ple_gated_values: PackedSlice,
    ple_conv_input: PackedSlice,
    gdn_qkv: PackedSlice,
    gdn_z: PackedSlice,
    gdn_a: PackedSlice,
    gdn_b: PackedSlice,
    gdn_convolved: PackedSlice,
    gdn_token_gates: PackedSlice,
    gdn_norm_q: PackedSlice,
    gdn_norm_k: PackedSlice,
    gdn_residual_weights: PackedSlice,
    gdn_query_coefficients: PackedSlice,
    gdn_decays_to_chunk_end: PackedSlice,
    gdn_decays_since_chunk_start: PackedSlice,
    gdn_heads_out: PackedSlice,
    gdn_gated_out: PackedSlice,
    qsa_q_gate: PackedSlice,
    qsa_k: PackedSlice,
    qsa_v: PackedSlice,
    qsa_prepared_q: PackedSlice,
    qsa_gate: PackedSlice,
    qsa_index_qk: PackedSlice,
    qsa_index_q: PackedSlice,
    qsa_selected_counts: PackedSlice,
    qsa_selected_indices: PackedSlice,
    qsa_split_k_scratch: PackedSlice,
    qsa_attn_out: PackedSlice,
    ws_moe_router_logits: PackedSlice,
    ws_moe_token_experts: PackedSlice,
    ws_moe_routing_weights: PackedSlice,
    ws_moe_shared_gate_scales: PackedSlice,
    ws_moe_grouped_row_token_indices: PackedSlice,
    ws_moe_assignment_grouped_row_indices: PackedSlice,
    ws_moe_block_histograms: PackedSlice,
    ws_moe_tile_experts: PackedSlice,
    ws_moe_tile_first_rows: PackedSlice,
    ws_moe_tile_row_counts: PackedSlice,
    ws_moe_tile_count: PackedSlice,
    ws_moe_routed_gate_up: PackedSlice,
    ws_moe_routed_swiglu: PackedSlice,
    ws_moe_routed_down: PackedSlice,
    ws_moe_routed_combined: PackedSlice,
    ws_moe_shared_gate: PackedSlice,
    ws_moe_shared_up: PackedSlice,
    ws_moe_shared_swiglu: PackedSlice,
    ws_moe_shared_out: PackedSlice,
    readout_hidden: PackedSlice,
    logits_f32: PackedSlice,
}

impl PlannedWorkspace {
    fn reserve(
        packer: &mut ArenaPacker,
        dims: &Qwen4ModelDimensions,
        tokens: u32,
        seqs: u32,
    ) -> Self {
        let hidden = dims.hidden_size.get();
        let vocab = dims.vocabulary_size.get();
        let hc_w = dims.hyper_width();
        let hc_low = dims.hyper_connection_low_rank.get();
        let gdn_qkv_w = dims.gdn_qkv_width();
        let gdn_val_w = dims.gdn_value_width();
        let gdn_key_w = dims.gdn_key_width();
        let gdn_v_heads = dims.linear_attention_value_head_count.get();
        let gdn_chunk = DeltaRuleChunkCoefficients::tokens_per_chunk().get();
        let qsa_q_w = dims.qsa_query_width();
        let qsa_kv_w = dims.qsa_kv_width();
        let qsa_idx_qk_w = dims.qsa_indexer_qk_width();
        let indexer_query_width = dims
            .indexer_query_head_count
            .get()
            .saturating_mul(dims.indexer_head_dim.get());
        let qsa_budget = dims.indexer_key_block_budget.get();
        let experts = dims.routed_expert_count.get();
        let routed_inter = dims.routed_expert_intermediate_size.get();
        let shared_inter = dims.shared_expert_intermediate_size.get();
        let assignments = tokens.saturating_mul(dims.active_expert_count.get());
        let max_tiles = ExpertRouting {
            expert_count: dims.routed_expert_count,
            experts_per_token: dims.active_expert_count,
        }
        .max_tile_count(NonZeroU32::MIN.saturating_add(assignments.saturating_sub(1)));

        Self {
            embedded_rows: packer.reserve(&[tokens, hidden], 2),
            hyper_states: packer.reserve(&[tokens, hc_w], 2),
            hyper_normed: packer.reserve(&[tokens, hc_w], 2),
            ws_hc_silu: packer.reserve(&[tokens, hc_low], 2),
            block_input: packer.reserve(&[tokens, hidden], 2),
            block_output: packer.reserve(&[tokens, hidden], 2),
            ple_embeddings: packer.reserve(&[tokens, dims.ple_embedding_dim.get()], 2),
            ple_keys: packer.reserve(&[tokens, hc_w], 2),
            ple_values: packer.reserve(&[tokens, hidden], 2),
            ple_keys_normed: packer.reserve(&[tokens, hc_w], 2),
            ple_queries_normed: packer.reserve(&[tokens, hc_w], 2),
            ple_gated_values: packer.reserve(&[tokens, hc_w], 2),
            ple_conv_input: packer.reserve(&[tokens, hc_w], 2),
            gdn_qkv: packer.reserve(&[tokens, gdn_qkv_w], 2),
            gdn_z: packer.reserve(&[tokens, gdn_val_w], 2),
            gdn_a: packer.reserve(&[tokens, gdn_v_heads], 2),
            gdn_b: packer.reserve(&[tokens, gdn_v_heads], 2),
            gdn_convolved: packer.reserve(&[tokens, gdn_qkv_w], 2),
            gdn_token_gates: packer
                .reserve(&[tokens, gdn_v_heads], size_of::<DeltaRuleTokenGate>()),
            gdn_norm_q: packer.reserve(&[tokens, gdn_key_w], 2),
            gdn_norm_k: packer.reserve(&[tokens, gdn_key_w], 2),
            gdn_residual_weights: packer.reserve(&[tokens, gdn_v_heads, gdn_chunk], 4),
            gdn_query_coefficients: packer.reserve(&[tokens, gdn_v_heads, gdn_chunk], 4),
            gdn_decays_to_chunk_end: packer.reserve(&[tokens, gdn_v_heads, gdn_chunk], 4),
            gdn_decays_since_chunk_start: packer.reserve(&[tokens, gdn_v_heads], 4),
            gdn_heads_out: packer.reserve(&[tokens, gdn_val_w], 2),
            gdn_gated_out: packer.reserve(&[tokens, gdn_val_w], 2),
            qsa_q_gate: packer.reserve(&[tokens, qsa_q_w.saturating_mul(2)], 2),
            qsa_k: packer.reserve(&[tokens, qsa_kv_w], 2),
            qsa_v: packer.reserve(&[tokens, qsa_kv_w], 2),
            qsa_prepared_q: packer.reserve(&[tokens, qsa_q_w], 2),
            qsa_gate: packer.reserve(&[tokens, qsa_q_w], 2),
            qsa_index_qk: packer.reserve(&[tokens, qsa_idx_qk_w], 2),
            qsa_index_q: packer.reserve(&[tokens, indexer_query_width], 2),
            qsa_selected_counts: packer.reserve(&[tokens], 4),
            qsa_selected_indices: packer.reserve(&[tokens, qsa_budget], 4),
            qsa_split_k_scratch: packer.reserve(
                &[
                    tokens,
                    dims.full_attention_query_head_count.get(),
                    QWEN4_SPARSE_ATTENTION_GQA8_SPLIT_K,
                    QWEN4_SPARSE_ATTENTION_GQA8_SPLIT_K_STRIDE_ELEMENTS,
                ],
                4,
            ),
            qsa_attn_out: packer.reserve(&[tokens, qsa_q_w], 2),
            ws_moe_router_logits: packer.reserve(&[tokens, experts], 4),
            ws_moe_token_experts: packer.reserve(&[assignments], 4),
            ws_moe_routing_weights: packer.reserve(&[assignments], 4),
            ws_moe_shared_gate_scales: packer.reserve(&[tokens], 4),
            ws_moe_grouped_row_token_indices: packer.reserve(&[assignments], 4),
            ws_moe_assignment_grouped_row_indices: packer.reserve(&[assignments], 4),
            ws_moe_block_histograms: packer
                .reserve(&[MULTI_BLOCK_EXPERT_GROUPING_MAX_BLOCKS, experts], 4),
            ws_moe_tile_experts: packer.reserve(&[max_tiles], 4),
            ws_moe_tile_first_rows: packer.reserve(&[max_tiles], 4),
            ws_moe_tile_row_counts: packer.reserve(&[max_tiles], 4),
            ws_moe_tile_count: packer.reserve(&[1], 4),
            ws_moe_routed_gate_up: packer
                .reserve(&[assignments, routed_inter.saturating_mul(2)], 2),
            ws_moe_routed_swiglu: packer.reserve(&[assignments, routed_inter], 2),
            ws_moe_routed_down: packer.reserve(&[assignments, hidden], 2),
            ws_moe_routed_combined: packer.reserve(&[tokens, hidden], 2),
            ws_moe_shared_gate: packer.reserve(&[tokens, shared_inter], 2),
            ws_moe_shared_up: packer.reserve(&[tokens, shared_inter], 2),
            ws_moe_shared_swiglu: packer.reserve(&[tokens, shared_inter], 2),
            ws_moe_shared_out: packer.reserve(&[tokens, hidden], 2),
            readout_hidden: packer.reserve(&[seqs, hidden], 2),
            logits_f32: packer.reserve(&[seqs, vocab], 4),
        }
    }

    fn carve(
        &self,
        arena: &CudaDeviceRegion,
    ) -> Result<WorkspaceRegions, Bf16ReferenceFixtureError> {
        Ok(WorkspaceRegions {
            embedded_rows: ArenaPacker::carve(arena, self.embedded_rows)?,
            hyper_states: ArenaPacker::carve(arena, self.hyper_states)?,
            hyper_normed: ArenaPacker::carve(arena, self.hyper_normed)?,
            ws_hc_silu: ArenaPacker::carve(arena, self.ws_hc_silu)?,
            block_input: ArenaPacker::carve(arena, self.block_input)?,
            block_output: ArenaPacker::carve(arena, self.block_output)?,
            ple_embeddings: ArenaPacker::carve(arena, self.ple_embeddings)?,
            ple_keys: ArenaPacker::carve(arena, self.ple_keys)?,
            ple_values: ArenaPacker::carve(arena, self.ple_values)?,
            ple_keys_normed: ArenaPacker::carve(arena, self.ple_keys_normed)?,
            ple_queries_normed: ArenaPacker::carve(arena, self.ple_queries_normed)?,
            ple_gated_values: ArenaPacker::carve(arena, self.ple_gated_values)?,
            ple_conv_input: ArenaPacker::carve(arena, self.ple_conv_input)?,
            gdn_qkv: ArenaPacker::carve(arena, self.gdn_qkv)?,
            gdn_z: ArenaPacker::carve(arena, self.gdn_z)?,
            gdn_a: ArenaPacker::carve(arena, self.gdn_a)?,
            gdn_b: ArenaPacker::carve(arena, self.gdn_b)?,
            gdn_convolved: ArenaPacker::carve(arena, self.gdn_convolved)?,
            gdn_token_gates: ArenaPacker::carve(arena, self.gdn_token_gates)?,
            gdn_norm_q: ArenaPacker::carve(arena, self.gdn_norm_q)?,
            gdn_norm_k: ArenaPacker::carve(arena, self.gdn_norm_k)?,
            gdn_residual_weights: ArenaPacker::carve(arena, self.gdn_residual_weights)?,
            gdn_query_coefficients: ArenaPacker::carve(arena, self.gdn_query_coefficients)?,
            gdn_decays_to_chunk_end: ArenaPacker::carve(arena, self.gdn_decays_to_chunk_end)?,
            gdn_decays_since_chunk_start: ArenaPacker::carve(
                arena,
                self.gdn_decays_since_chunk_start,
            )?,
            gdn_heads_out: ArenaPacker::carve(arena, self.gdn_heads_out)?,
            gdn_gated_out: ArenaPacker::carve(arena, self.gdn_gated_out)?,
            qsa_q_gate: ArenaPacker::carve(arena, self.qsa_q_gate)?,
            qsa_k: ArenaPacker::carve(arena, self.qsa_k)?,
            qsa_v: ArenaPacker::carve(arena, self.qsa_v)?,
            qsa_prepared_q: ArenaPacker::carve(arena, self.qsa_prepared_q)?,
            qsa_gate: ArenaPacker::carve(arena, self.qsa_gate)?,
            qsa_index_qk: ArenaPacker::carve(arena, self.qsa_index_qk)?,
            qsa_index_q: ArenaPacker::carve(arena, self.qsa_index_q)?,
            qsa_selected_counts: ArenaPacker::carve(arena, self.qsa_selected_counts)?,
            qsa_selected_indices: ArenaPacker::carve(arena, self.qsa_selected_indices)?,
            qsa_split_k_scratch: ArenaPacker::carve(arena, self.qsa_split_k_scratch)?,
            qsa_attn_out: ArenaPacker::carve(arena, self.qsa_attn_out)?,
            ws_moe_router_logits: ArenaPacker::carve(arena, self.ws_moe_router_logits)?,
            ws_moe_token_experts: ArenaPacker::carve(arena, self.ws_moe_token_experts)?,
            ws_moe_routing_weights: ArenaPacker::carve(arena, self.ws_moe_routing_weights)?,
            ws_moe_shared_gate_scales: ArenaPacker::carve(arena, self.ws_moe_shared_gate_scales)?,
            ws_moe_grouped_row_token_indices: ArenaPacker::carve(
                arena,
                self.ws_moe_grouped_row_token_indices,
            )?,
            ws_moe_assignment_grouped_row_indices: ArenaPacker::carve(
                arena,
                self.ws_moe_assignment_grouped_row_indices,
            )?,
            ws_moe_block_histograms: ArenaPacker::carve(arena, self.ws_moe_block_histograms)?,
            ws_moe_tile_experts: ArenaPacker::carve(arena, self.ws_moe_tile_experts)?,
            ws_moe_tile_first_rows: ArenaPacker::carve(arena, self.ws_moe_tile_first_rows)?,
            ws_moe_tile_row_counts: ArenaPacker::carve(arena, self.ws_moe_tile_row_counts)?,
            ws_moe_tile_count: ArenaPacker::carve(arena, self.ws_moe_tile_count)?,
            ws_moe_routed_gate_up: ArenaPacker::carve(arena, self.ws_moe_routed_gate_up)?,
            ws_moe_routed_swiglu: ArenaPacker::carve(arena, self.ws_moe_routed_swiglu)?,
            ws_moe_routed_down: ArenaPacker::carve(arena, self.ws_moe_routed_down)?,
            ws_moe_routed_combined: ArenaPacker::carve(arena, self.ws_moe_routed_combined)?,
            ws_moe_shared_gate: ArenaPacker::carve(arena, self.ws_moe_shared_gate)?,
            ws_moe_shared_up: ArenaPacker::carve(arena, self.ws_moe_shared_up)?,
            ws_moe_shared_swiglu: ArenaPacker::carve(arena, self.ws_moe_shared_swiglu)?,
            ws_moe_shared_out: ArenaPacker::carve(arena, self.ws_moe_shared_out)?,
            readout_hidden: ArenaPacker::carve(arena, self.readout_hidden)?,
            logits_f32: ArenaPacker::carve(arena, self.logits_f32)?,
        })
    }
}

pub const TOKENS_PER_KV_PAGE: u32 = 64;

pub struct LayerWeightRegions {
    pub vocab_matrix: CudaDeviceRegion,
    pub rotary_inv_freq_f32: CudaDeviceRegion,
    pub hc_norm: CudaDeviceRegion,
    pub hc_down: CudaDeviceRegion,
    pub hc_up: CudaDeviceRegion,
    pub hc_inject: CudaDeviceRegion,
    pub gdn_decay_rates_f64: CudaDeviceRegion,
    pub gdn_dt_biases_f64: CudaDeviceRegion,
    pub gdn_conv1d_f32: CudaDeviceRegion,
    pub gdn_in_proj_qkv: CudaDeviceRegion,
    pub gdn_in_proj_z: CudaDeviceRegion,
    pub gdn_in_proj_a: CudaDeviceRegion,
    pub gdn_in_proj_b: CudaDeviceRegion,
    pub gdn_norm_f32: CudaDeviceRegion,
    pub gdn_out_proj: CudaDeviceRegion,
    pub qsa_q_proj: CudaDeviceRegion,
    pub qsa_k_proj: CudaDeviceRegion,
    pub qsa_v_proj: CudaDeviceRegion,
    pub qsa_o_proj: CudaDeviceRegion,
    pub qsa_q_norm: CudaDeviceRegion,
    pub qsa_k_norm: CudaDeviceRegion,
    pub qsa_indexer_qk_proj: CudaDeviceRegion,
    pub qsa_indexer_q_norm: CudaDeviceRegion,
    pub qsa_indexer_k_norm: CudaDeviceRegion,
    pub ple_conv1d: CudaDeviceRegion,
    pub ple_key_proj: CudaDeviceRegion,
    pub ple_value_proj: CudaDeviceRegion,
    pub ple_norm_conv: CudaDeviceRegion,
    pub ple_norm_key: CudaDeviceRegion,
    pub ple_norm_query: CudaDeviceRegion,
    pub moe_router_gate: CudaDeviceRegion,
    pub moe_shared_gate_proj: CudaDeviceRegion,
    pub moe_shared_up_proj: CudaDeviceRegion,
    pub moe_shared_down_proj: CudaDeviceRegion,
    pub moe_shared_expert_gate: CudaDeviceRegion,
    pub moe_experts_gate_up_proj: CudaDeviceRegion,
    pub moe_experts_down_proj: CudaDeviceRegion,
}

pub struct SequenceStateRegions {
    pub token_ids: CudaDeviceRegion,
    pub token_positions: CudaDeviceRegion,
    pub token_page_table_offsets: CudaDeviceRegion,
    pub page_tables: CudaDeviceRegion,
    pub sequence_slots: CudaDeviceRegion,
    pub sequence_token_starts: CudaDeviceRegion,
    pub sequence_token_counts: CudaDeviceRegion,
    pub sequence_past_lengths: CudaDeviceRegion,
    pub sequence_page_table_offsets: CudaDeviceRegion,
    pub conv_token_chunks: CudaDeviceRegion,
    pub delta_rule_chunks: CudaDeviceRegion,
    pub readout_row_indices: CudaDeviceRegion,
    pub empty_mid_segment_saves: MidSegmentSnapshotSaves,
    pub gdn_state_pool: CudaDeviceRegion,
    pub gdn_fragment_addresses: CudaDeviceRegion,
    pub gdn_fragments_per_slot: NonZeroU32,
    pub gdn_first_value_head: u32,
    pub gdn_first_open_chunk_rows: u32,
    pub gdn_first_open_chunk_keys: u32,
    pub ple_conv_states: CudaDeviceRegion,
    pub qsa_key_pages: CudaDeviceRegion,
    pub qsa_value_pages: CudaDeviceRegion,
    pub qsa_compressed_key_pages: CudaDeviceRegion,
    pub qsa_tail_states: CudaDeviceRegion,
    pub kv_page_count: NonZeroU32,
}

pub struct WorkspaceRegions {
    pub embedded_rows: CudaDeviceRegion,
    pub hyper_states: CudaDeviceRegion,
    pub hyper_normed: CudaDeviceRegion,
    pub ws_hc_silu: CudaDeviceRegion,
    pub block_input: CudaDeviceRegion,
    pub block_output: CudaDeviceRegion,
    pub ple_embeddings: CudaDeviceRegion,
    pub ple_keys: CudaDeviceRegion,
    pub ple_values: CudaDeviceRegion,
    pub ple_keys_normed: CudaDeviceRegion,
    pub ple_queries_normed: CudaDeviceRegion,
    pub ple_gated_values: CudaDeviceRegion,
    pub ple_conv_input: CudaDeviceRegion,
    pub gdn_qkv: CudaDeviceRegion,
    pub gdn_z: CudaDeviceRegion,
    pub gdn_a: CudaDeviceRegion,
    pub gdn_b: CudaDeviceRegion,
    pub gdn_convolved: CudaDeviceRegion,
    pub gdn_token_gates: CudaDeviceRegion,
    pub gdn_norm_q: CudaDeviceRegion,
    pub gdn_norm_k: CudaDeviceRegion,
    pub gdn_residual_weights: CudaDeviceRegion,
    pub gdn_query_coefficients: CudaDeviceRegion,
    pub gdn_decays_to_chunk_end: CudaDeviceRegion,
    pub gdn_decays_since_chunk_start: CudaDeviceRegion,
    pub gdn_heads_out: CudaDeviceRegion,
    pub gdn_gated_out: CudaDeviceRegion,
    pub qsa_q_gate: CudaDeviceRegion,
    pub qsa_k: CudaDeviceRegion,
    pub qsa_v: CudaDeviceRegion,
    pub qsa_prepared_q: CudaDeviceRegion,
    pub qsa_gate: CudaDeviceRegion,
    pub qsa_index_qk: CudaDeviceRegion,
    pub qsa_index_q: CudaDeviceRegion,
    pub qsa_selected_counts: CudaDeviceRegion,
    pub qsa_selected_indices: CudaDeviceRegion,
    pub qsa_split_k_scratch: CudaDeviceRegion,
    pub qsa_attn_out: CudaDeviceRegion,
    pub ws_moe_router_logits: CudaDeviceRegion,
    pub ws_moe_token_experts: CudaDeviceRegion,
    pub ws_moe_routing_weights: CudaDeviceRegion,
    pub ws_moe_shared_gate_scales: CudaDeviceRegion,
    pub ws_moe_grouped_row_token_indices: CudaDeviceRegion,
    pub ws_moe_assignment_grouped_row_indices: CudaDeviceRegion,
    pub ws_moe_block_histograms: CudaDeviceRegion,
    pub ws_moe_tile_experts: CudaDeviceRegion,
    pub ws_moe_tile_first_rows: CudaDeviceRegion,
    pub ws_moe_tile_row_counts: CudaDeviceRegion,
    pub ws_moe_tile_count: CudaDeviceRegion,
    pub ws_moe_routed_gate_up: CudaDeviceRegion,
    pub ws_moe_routed_swiglu: CudaDeviceRegion,
    pub ws_moe_routed_down: CudaDeviceRegion,
    pub ws_moe_routed_combined: CudaDeviceRegion,
    pub ws_moe_shared_gate: CudaDeviceRegion,
    pub ws_moe_shared_up: CudaDeviceRegion,
    pub ws_moe_shared_swiglu: CudaDeviceRegion,
    pub ws_moe_shared_out: CudaDeviceRegion,
    pub readout_hidden: CudaDeviceRegion,
    pub logits_f32: CudaDeviceRegion,
}

pub struct StreamingLayerArenas {
    allocation: CudaDeviceAllocation,
    pub weights: LayerWeightRegions,
    pub state: SequenceStateRegions,
    pub ws: WorkspaceRegions,
}

impl StreamingLayerArenas {
    pub fn allocate(
        device: &CudaDevice,
        dims: &Qwen4ModelDimensions,
        token_count: NonZeroU32,
        sequence_count: NonZeroU32,
        kv_page_count: NonZeroU32,
        max_chunks: u32,
    ) -> Result<Self, Bf16ReferenceFixtureError> {
        let mut packer = ArenaPacker::new();
        let weights = PlannedLayerWeights::reserve(&mut packer, dims);
        let state = PlannedStateAndMetadata::reserve(
            &mut packer,
            dims,
            token_count.get(),
            sequence_count.get(),
            kv_page_count.get(),
            max_chunks,
        );
        let ws =
            PlannedWorkspace::reserve(&mut packer, dims, token_count.get(), sequence_count.get());

        let allocation = device
            .allocate_memory(packer.cursor)
            .map_err(Bf16ReferenceFixtureError::CudaDriver)?;
        let arenas = match Self::carve_all(&allocation.region, kv_page_count, &weights, &state, &ws)
        {
            Ok(CarvedLayerArenas { weights, state, ws }) => Self {
                allocation,
                weights,
                state,
                ws,
            },
            Err(error) => {
                let _: Result<(), _> = device.free_memory(allocation);
                return Err(error);
            }
        };
        if let Err(error) =
            arenas.initialize_static_tables(device, dims, sequence_count.get(), &state)
        {
            let _: Result<(), _> = arenas.free(device);
            return Err(error);
        }
        Ok(arenas)
    }

    pub fn free(self, device: &CudaDevice) -> Result<(), Bf16ReferenceFixtureError> {
        device
            .free_memory(self.allocation)
            .map_err(Bf16ReferenceFixtureError::CudaDriver)
    }

    pub fn upload_bf16_as_f32(
        device: &CudaDevice,
        checkpoint: &ValidatedSafetensorsCheckpoint,
        name: &str,
        region: &CudaDeviceRegion,
    ) -> Result<(), Bf16ReferenceFixtureError> {
        let raw = checkpoint
            .tensor(name)
            .and_then(LocatedTensor::read_bytes)
            .map_err(|source| Bf16ReferenceFixtureError::CheckpointTensor {
                name: name.to_owned(),
                source: Box::new(source),
            })?;
        let bytes: Vec<u8> = raw
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|&bits| Bf16Dtype::value_of_bits(u16::from_le_bytes(bits)).to_le_bytes())
            .collect();
        device
            .copy_to_device(region, 0, &bytes)
            .map_err(Bf16ReferenceFixtureError::CudaDriver)
    }

    pub fn upload_bf16_as_f64(
        device: &CudaDevice,
        checkpoint: &ValidatedSafetensorsCheckpoint,
        name: &str,
        region: &CudaDeviceRegion,
        transform: impl Fn(f64) -> f64,
    ) -> Result<(), Bf16ReferenceFixtureError> {
        let raw = checkpoint
            .tensor(name)
            .and_then(LocatedTensor::read_bytes)
            .map_err(|source| Bf16ReferenceFixtureError::CheckpointTensor {
                name: name.to_owned(),
                source: Box::new(source),
            })?;
        let bytes: Vec<u8> = raw
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|&bits| {
                transform(f64::from(Bf16Dtype::value_of_bits(u16::from_le_bytes(
                    bits,
                ))))
                .to_le_bytes()
            })
            .collect();
        device
            .copy_to_device(region, 0, &bytes)
            .map_err(Bf16ReferenceFixtureError::CudaDriver)
    }

    pub fn upload_sparse_bf16_ple_embeddings(
        &self,
        device: &CudaDevice,
        checkpoint: &ValidatedSafetensorsCheckpoint,
        dims: &Qwen4ModelDimensions,
        sequences: &[Vec<u32>],
    ) -> Result<(), Bf16ReferenceFixtureError> {
        let prefix = format!(
            "model.language_model.layers.{}.ple.ple_embedding",
            dims.ple_layer_index
        );
        let read_i64 = |suffix: &str| -> Result<Vec<i64>, Bf16ReferenceFixtureError> {
            let name = format!("{prefix}.{suffix}");
            let raw = checkpoint
                .tensor(&name)
                .and_then(LocatedTensor::read_bytes)
                .map_err(|source| Bf16ReferenceFixtureError::CheckpointTensor {
                    name,
                    source: Box::new(source),
                })?;
            I64Dtype::decode_le_i64(&raw).ok_or(Bf16ReferenceFixtureError::InvalidInput {
                reason: "PLE i64 metadata buffer has invalid byte length",
            })
        };
        let multipliers = read_i64("layer_multipliers")?;
        let offsets = read_i64("ngram_heads_offsets")?;
        let vocab_sizes = read_i64("ngram_heads_vocab_sizes")?;
        let first_shard_name = format!("{prefix}.ngram_embedding.shard_0.weight");
        let first_shard = checkpoint.tensor(&first_shard_name).map_err(|source| {
            Bf16ReferenceFixtureError::CheckpointTensor {
                name: first_shard_name,
                source: Box::new(source),
            }
        })?;
        let rows_per_shard = first_shard.schema_entry.shape.first().copied().ok_or(
            Bf16ReferenceFixtureError::InvalidInput {
                reason: "empty PLE shard shape",
            },
        )?;
        let total_rows = rows_per_shard.saturating_mul(u64::from(dims.ple_shard_count.get()));
        let hash = Qwen4NgramHashParameters::from_checkpoint_buffers(
            &multipliers,
            &offsets,
            &vocab_sizes,
            dims.eos_token_id,
            total_rows,
        )
        .map_err(Bf16ReferenceFixtureError::NgramHash)?;

        let row_bytes = u64::from(dims.ple_ngram_head_dim()).saturating_mul(2);
        let mut ple_shards: Vec<&LocatedTensor> =
            Vec::with_capacity(dims.ple_shard_count.get() as usize);
        for shard_idx in 0..dims.ple_shard_count.get() {
            let name = format!("{prefix}.ngram_embedding.shard_{shard_idx}.weight");
            ple_shards.push(checkpoint.tensor(&name).map_err(|source| {
                Bf16ReferenceFixtureError::CheckpointTensor {
                    name,
                    source: Box::new(source),
                }
            })?);
        }

        let total_tokens: usize = sequences.iter().map(Vec::len).sum();
        let mut host_embeddings = Vec::with_capacity(
            total_tokens
                .saturating_mul(dims.ple_embedding_dim.get() as usize)
                .saturating_mul(2),
        );
        for seq_tokens in sequences {
            let mut row_groups = vec![[0_u64; PLE_NGRAM_HEAD_COUNT]; seq_tokens.len()];
            hash.hash_sequence_tokens(
                [dims.eos_token_id, dims.eos_token_id],
                seq_tokens,
                &mut row_groups,
            )
            .map_err(Bf16ReferenceFixtureError::NgramHash)?;
            for row_ids in row_groups {
                for row_id in row_ids {
                    let shard_idx =
                        usize::try_from(row_id.checked_div(rows_per_shard).unwrap_or(0))
                            .unwrap_or(0);
                    let local_row = row_id.checked_rem(rows_per_shard).unwrap_or(0);
                    let shard = ple_shards.get(shard_idx).ok_or(
                        Bf16ReferenceFixtureError::InvalidInput {
                            reason: "PLE row shard index out of bounds",
                        },
                    )?;
                    let row_data = shard
                        .read_ranges(&[TensorByteRange {
                            offset: local_row.saturating_mul(row_bytes),
                            length: row_bytes,
                        }])
                        .map_err(|source| Bf16ReferenceFixtureError::CheckpointTensor {
                            name: shard.schema_entry.name.clone(),
                            source: Box::new(source),
                        })?;
                    host_embeddings.extend_from_slice(&row_data);
                }
            }
        }

        device
            .copy_to_device(&self.ws.ple_embeddings, 0, &host_embeddings)
            .map_err(Bf16ReferenceFixtureError::CudaDriver)
    }

    pub fn upload_tensor_bytes(
        device: &CudaDevice,
        checkpoint: &ValidatedSafetensorsCheckpoint,
        name: &str,
        region: &CudaDeviceRegion,
    ) -> Result<(), Bf16ReferenceFixtureError> {
        let bytes = checkpoint
            .tensor(name)
            .and_then(LocatedTensor::read_bytes)
            .map_err(|source| Bf16ReferenceFixtureError::CheckpointTensor {
                name: name.to_owned(),
                source: Box::new(source),
            })?;
        device
            .copy_to_device(region, 0, &bytes)
            .map_err(Bf16ReferenceFixtureError::CudaDriver)
    }

    pub fn upload_u32_slice(
        device: &CudaDevice,
        region: &CudaDeviceRegion,
        words: &[u32],
    ) -> Result<(), Bf16ReferenceFixtureError> {
        let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        device
            .copy_to_device(region, 0, &bytes)
            .map_err(Bf16ReferenceFixtureError::CudaDriver)
    }

    fn carve_all(
        arena_region: &CudaDeviceRegion,
        kv_page_count: NonZeroU32,
        weights: &PlannedLayerWeights,
        state: &PlannedStateAndMetadata,
        ws: &PlannedWorkspace,
    ) -> Result<CarvedLayerArenas, Bf16ReferenceFixtureError> {
        let weights = weights.carve(arena_region)?;
        let state = state.carve(arena_region, kv_page_count)?;
        let ws = ws.carve(arena_region)?;
        Ok(CarvedLayerArenas { weights, state, ws })
    }

    fn initialize_static_tables(
        &self,
        device: &CudaDevice,
        &Qwen4ModelDimensions {
            full_attention_rotary_dim,
            rope_theta,
            ..
        }: &Qwen4ModelDimensions,
        seqs: u32,
        PlannedStateAndMetadata {
            gdn_slot_bytes,
            gdn_frag_offsets,
            ..
        }: &PlannedStateAndMetadata,
    ) -> Result<(), Bf16ReferenceFixtureError> {
        let mut addr_bytes = Vec::with_capacity(
            (seqs as usize)
                .saturating_mul(gdn_frag_offsets.len())
                .saturating_mul(8),
        );
        for slot in 0..(seqs as usize) {
            let slot_base = self
                .state
                .gdn_state_pool
                .device_pointer
                .saturating_add(slot.saturating_mul(*gdn_slot_bytes) as u64);
            for &off in gdn_frag_offsets {
                addr_bytes.extend_from_slice(&slot_base.saturating_add(off as u64).to_le_bytes());
            }
        }
        let rotary_dim_u16 = u16::try_from(full_attention_rotary_dim.get()).unwrap_or(0);
        let inv_freq_bytes: Vec<u8> = (0..rotary_dim_u16)
            .step_by(2)
            .flat_map(|even_dim| {
                rope_theta
                    .powf(-f32::from(even_dim) / f32::from(rotary_dim_u16))
                    .to_le_bytes()
            })
            .collect();

        device
            .copy_to_device(&self.state.gdn_fragment_addresses, 0, &addr_bytes)
            .and_then(|()| {
                device.copy_to_device(&self.weights.rotary_inv_freq_f32, 0, &inv_freq_bytes)
            })
            .and_then(|()| {
                device.zero_memory(&self.state.empty_mid_segment_saves.sequence_snapshot_starts)
            })
            .and_then(|()| {
                device.zero_memory(&self.state.empty_mid_segment_saves.sequence_snapshot_counts)
            })
            .and_then(|()| {
                device.zero_memory(
                    &self
                        .state
                        .empty_mid_segment_saves
                        .snapshot_token_counts_in_segment,
                )
            })
            .and_then(|()| {
                device.zero_memory(&self.state.empty_mid_segment_saves.fragment_addresses)
            })
            .map_err(Bf16ReferenceFixtureError::CudaDriver)
    }
}
