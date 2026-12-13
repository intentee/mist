use std::error::Error;
use std::num::NonZeroU32;

use mist_cuda_dependent_launch::dependent_launch::DependentLaunch;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_device_allocation::CudaDeviceAllocation;
use mist_cuda_driver_api::cuda_stream::CudaStream;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::bf16_rounding::Bf16Rounding;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_qwen4_sparse_attention_kernels::compress_index_keys::CompressIndexKeys;
use mist_cuda_qwen4_sparse_attention_kernels::prepare_index_queries::PrepareIndexQueries;
use mist_cuda_qwen4_sparse_attention_kernels::prepare_qkv_and_write_kv_pages::PrepareQkvAndWriteKvPages;
use mist_cuda_qwen4_sparse_attention_kernels::qwen4_sparse_attention_kernels::Qwen4SparseAttentionKernels;
use mist_cuda_qwen4_sparse_attention_kernels::qwen4_sparse_attention_launch::Qwen4SparseAttentionLaunch;
use mist_cuda_qwen4_sparse_attention_kernels::score_and_select_key_blocks::ScoreAndSelectKeyBlocks;
use mist_cuda_qwen4_sparse_attention_kernels::sparse_attend_and_gate::SparseAttendAndGate;
use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_f64_vector_math::sigmoid::sigmoid;

fn encode_u32_bytes(values: &[u32]) -> Vec<u8> {
    values.iter().copied().flat_map(u32::to_le_bytes).collect()
}

fn rms_norm_unit_offset(values: &[f64], weight_rounded: &[f64], eps: f64) -> Vec<f64> {
    let dim = f64::from(u32::try_from(values.len()).unwrap_or(1));
    let mean_sq = values.iter().map(|element| element * element).sum::<f64>() / dim;
    let inv_rms = 1.0_f64 / (mean_sq + eps).sqrt();
    values
        .iter()
        .zip(weight_rounded.iter())
        .map(|(&element, &weight_val)| element * inv_rms * (1.0_f64 + weight_val))
        .collect()
}

fn apply_partial_rope_f64(mut head: Vec<f64>, inv_freq: &[f32], position: u32) -> Vec<f64> {
    let half = inv_freq.len();
    for pair_index in 0..half {
        let angle =
            f64::from(position) * f64::from(inv_freq.get(pair_index).copied().unwrap_or(0.0_f32));
        let cos = angle.cos();
        let sin = angle.sin();
        let first = head.get(pair_index).copied().unwrap_or(0.0_f64);
        let second = head
            .get(pair_index.saturating_add(half))
            .copied()
            .unwrap_or(0.0_f64);
        if let Some(slot) = head.get_mut(pair_index) {
            *slot = first.mul_add(cos, -(second * sin));
        }
        if let Some(slot) = head.get_mut(pair_index.saturating_add(half)) {
            *slot = second.mul_add(cos, first * sin);
        }
    }
    head
}

fn run_indexer_compression(
    device: &CudaDevice,
    stream: &CudaStream,
    kernels: &Qwen4SparseAttentionKernels,
    &IndexerCompressionRun {
        index_qk,
        k_norm,
        inv_freq,
        page_tables,
    }: &IndexerCompressionRun<'_>,
    chunks: &[u32],
) -> Result<IndexerCompressionOutput, Box<dyn Error>> {
    let mem = KernelCaseDeviceMemory { device };
    let tail_dev = mem.allocated(3 * 8 * 2)?;
    let comp_pages_dev = mem.allocated(3 * 2 * 8 * 2)?;
    device.zero_memory(&tail_dev)?;
    device.zero_memory(&comp_pages_dev)?;
    let slots_dev = mem.uploaded(&encode_u32_bytes(&[0]))?;
    let pt_off_dev = mem.uploaded(&encode_u32_bytes(&[0]))?;

    let mut cursor = 0_u32;
    for &chunk_len in chunks {
        let starts_dev = mem.uploaded(&encode_u32_bytes(&[cursor]))?;
        let counts_dev = mem.uploaded(&encode_u32_bytes(&[chunk_len]))?;
        let past_dev = mem.uploaded(&encode_u32_bytes(&[cursor]))?;
        kernels.launch_on_stream(
            device,
            stream,
            &Qwen4SparseAttentionLaunch::CompressIndexKeys(CompressIndexKeys {
                index_qk_rows: *index_qk,
                key_norm_weight: *k_norm,
                rotary_inv_freq: *inv_freq,
                epsilon: 1e-6_f64,
                compression_tail_states: *tail_dev,
                compressed_key_pages: *comp_pages_dev,
                page_tables: *page_tables,
                sequence_slots: *slots_dev,
                sequence_page_table_offsets: *pt_off_dev,
                sequence_token_starts: *starts_dev,
                sequence_token_counts: *counts_dev,
                sequence_past_lengths: *past_dev,
                indexer_query_head_count: NonZeroU32::new(2).ok_or("zero")?,
                indexer_head_dim: NonZeroU32::new(8).ok_or("zero")?,
                rotary_dim: NonZeroU32::new(4).ok_or("zero")?,
                compress_ratio: NonZeroU32::new(4).ok_or("zero")?,
                key_blocks_per_page: NonZeroU32::new(2).ok_or("zero")?,
                compressed_key_page_stride_elements: NonZeroU32::new(16).ok_or("zero")?,
                page_count: NonZeroU32::new(3).ok_or("zero")?,
                slot_count: NonZeroU32::new(1).ok_or("zero")?,
                sequence_count: NonZeroU32::new(1).ok_or("zero")?,
                total_token_count: NonZeroU32::new(18).ok_or("zero")?,
                defer_tail_update: false,
                kv_position_offset: 0,
            }),
            DependentLaunch::AtCompletion,
        )?;
        stream.synchronize(device)?;
        for alloc in [past_dev, counts_dev, starts_dev] {
            device.free_memory(alloc)?;
        }
        cursor = cursor.saturating_add(chunk_len);
    }

    let tail_values = mem.downloaded(&tail_dev, &Bf16Dtype)?;
    let page_values = mem.downloaded(&comp_pages_dev, &Bf16Dtype)?;
    for alloc in [pt_off_dev, slots_dev, tail_dev] {
        device.free_memory(alloc)?;
    }
    Ok(IndexerCompressionOutput {
        compressed_pages_dev: comp_pages_dev,
        tail_values,
        page_values,
    })
}

fn reference_prepared_q_and_k(
    q_gate_rounded: &[f64],
    raw_k_rounded: &[f64],
    q_norm_rounded: &[f64],
    k_norm_rounded: &[f64],
    inv_freq_host: &[f32],
) -> PreparedQkReference {
    let mut q_ref = Vec::with_capacity(11 * 4 * 8);
    let mut k_ref = Vec::with_capacity(11 * 2 * 8);
    for token in 0_usize..11 {
        let pos = u32::try_from(token).unwrap_or(0);
        for q_head in 0_usize..4 {
            let base = token
                .saturating_mul(4)
                .saturating_add(q_head)
                .saturating_mul(16);
            let raw = q_gate_rounded
                .get(base..base.saturating_add(8))
                .unwrap_or(&[]);
            let normed = rms_norm_unit_offset(raw, q_norm_rounded, 1e-6_f64);
            q_ref.extend(apply_partial_rope_f64(normed, inv_freq_host, pos));
        }
        for kv_head in 0_usize..2 {
            let base = token
                .saturating_mul(2)
                .saturating_add(kv_head)
                .saturating_mul(8);
            let raw = raw_k_rounded
                .get(base..base.saturating_add(8))
                .unwrap_or(&[]);
            let normed = rms_norm_unit_offset(raw, k_norm_rounded, 1e-6_f64);
            k_ref.extend(apply_partial_rope_f64(normed, inv_freq_host, pos));
        }
    }
    PreparedQkReference { q_ref, k_ref }
}

fn reference_sparse_attention_token(
    QsaReferenceInputs {
        q_prepared,
        gate_rows,
        k_prepared,
        v_rounded,
        selected_groups,
        position,
    }: QsaReferenceInputs<'_>,
) -> Vec<f64> {
    let scale = 1.0_f64 / 8.0_f64.sqrt();
    let complete_groups = position.saturating_add(1) / 4;
    let mut kv_positions: Vec<usize> = Vec::new();
    for &group in selected_groups {
        for offset in 0_u32..4 {
            kv_positions
                .push(usize::try_from(group.saturating_mul(4).saturating_add(offset)).unwrap_or(0));
        }
    }
    for kv_pos in complete_groups.saturating_mul(4)..=position {
        kv_positions.push(usize::try_from(kv_pos).unwrap_or(0));
    }

    let mut out = Vec::with_capacity(4 * 8);
    let token_idx = usize::try_from(position).unwrap_or(0);
    for q_head in 0_usize..4 {
        let kv_head = q_head / 2;
        let q_base = token_idx
            .saturating_mul(4)
            .saturating_add(q_head)
            .saturating_mul(8);
        let q_slice = q_prepared
            .get(q_base..q_base.saturating_add(8))
            .unwrap_or(&[]);
        let mut scores = Vec::with_capacity(kv_positions.len());
        let mut max_score = f64::NEG_INFINITY;
        for &kv_pos in &kv_positions {
            let k_base = kv_pos
                .saturating_mul(2)
                .saturating_add(kv_head)
                .saturating_mul(8);
            let k_slice = k_prepared
                .get(k_base..k_base.saturating_add(8))
                .unwrap_or(&[]);
            let dot = q_slice
                .iter()
                .zip(k_slice.iter())
                .fold(0.0_f64, |acc, (&query_val, &key_val)| {
                    query_val.mul_add(key_val, acc)
                })
                * scale;
            max_score = max_score.max(dot);
            scores.push(dot);
        }
        let weights: Vec<f64> = scores
            .iter()
            .map(|&score| (score - max_score).exp())
            .collect();
        let sum_w: f64 = weights.iter().sum();
        for col in 0_usize..8 {
            let mut acc = 0.0_f64;
            for (&kv_pos, &weight) in kv_positions.iter().zip(weights.iter()) {
                let v_idx = kv_pos
                    .saturating_mul(2)
                    .saturating_add(kv_head)
                    .saturating_mul(8)
                    .saturating_add(col);
                let value_element = v_rounded.get(v_idx).copied().unwrap_or(0.0_f64);
                acc = (weight / sum_w).mul_add(value_element, acc);
            }
            let gate = sigmoid(
                gate_rows
                    .get(q_base.saturating_add(col))
                    .copied()
                    .unwrap_or(0.0_f64),
            );
            out.push(acc * gate);
        }
    }
    out
}

fn build_qkv_and_attend_launches(
    QkvAttendBuffers {
        q_gate,
        keys,
        values,
        q_norm,
        k_norm,
        inv_freq,
        page_tables,
        pt_offsets,
        positions,
        prepared_q,
        gate_out,
        key_pages,
        value_pages,
        attn_out,
        selected_counts,
        selected_indices,
    }: &QkvAttendBuffers,
) -> [Qwen4SparseAttentionLaunch; 2] {
    [
        Qwen4SparseAttentionLaunch::PrepareQkvAndWriteKvPages(PrepareQkvAndWriteKvPages {
            query_gate_rows: **q_gate,
            raw_keys: **keys,
            raw_values: **values,
            query_norm_weight: **q_norm,
            key_norm_weight: **k_norm,
            rotary_inv_freq: **inv_freq,
            page_tables: **page_tables,
            token_page_table_offsets: **pt_offsets,
            token_positions: **positions,
            epsilon: 1e-6_f64,
            query_head_count: NonZeroU32::new(4).unwrap_or(NonZeroU32::MIN),
            kv_head_count: NonZeroU32::new(2).unwrap_or(NonZeroU32::MIN),
            head_dim: NonZeroU32::new(8).unwrap_or(NonZeroU32::MIN),
            rotary_dim: NonZeroU32::new(4).unwrap_or(NonZeroU32::MIN),
            tokens_per_page: NonZeroU32::new(4).unwrap_or(NonZeroU32::MIN),
            kv_page_stride_elements: NonZeroU32::new(64).unwrap_or(NonZeroU32::MIN),
            page_count: NonZeroU32::new(3).unwrap_or(NonZeroU32::MIN),
            token_count: NonZeroU32::new(11).unwrap_or(NonZeroU32::MIN),
            prepared_queries: **prepared_q,
            attention_gate_rows: **gate_out,
            key_pages: **key_pages,
            value_pages: **value_pages,
            kv_position_offset: 0,
        }),
        Qwen4SparseAttentionLaunch::SparseAttendAndGate(SparseAttendAndGate {
            prepared_queries: **prepared_q,
            attention_gate_rows: **gate_out,
            key_pages: **key_pages,
            value_pages: **value_pages,
            page_tables: **page_tables,
            token_page_table_offsets: **pt_offsets,
            token_positions: **positions,
            selected_key_block_counts: **selected_counts,
            selected_key_block_indices: **selected_indices,
            split_k_scratch: **attn_out,
            query_head_count: NonZeroU32::new(4).unwrap_or(NonZeroU32::MIN),
            kv_head_count: NonZeroU32::new(2).unwrap_or(NonZeroU32::MIN),
            head_dim: NonZeroU32::new(8).unwrap_or(NonZeroU32::MIN),
            compress_ratio: NonZeroU32::new(4).unwrap_or(NonZeroU32::MIN),
            key_block_budget: NonZeroU32::new(1).unwrap_or(NonZeroU32::MIN),
            tokens_per_page: NonZeroU32::new(4).unwrap_or(NonZeroU32::MIN),
            kv_page_stride_elements: NonZeroU32::new(64).unwrap_or(NonZeroU32::MIN),
            page_count: NonZeroU32::new(3).unwrap_or(NonZeroU32::MIN),
            token_count: NonZeroU32::new(11).unwrap_or(NonZeroU32::MIN),
            attention_output: **attn_out,
            kv_position_offset: 0,
        }),
    ]
}

fn free_all(
    device: &CudaDevice,
    allocations: impl IntoIterator<Item = CudaDeviceAllocation>,
) -> Result<(), Box<dyn Error>> {
    for allocation in allocations {
        device.free_memory(allocation)?;
    }
    Ok(())
}

fn upload_qkv_attend_buffers(
    mem: KernelCaseDeviceMemory<'_>,
    QkvHostInputs {
        q_gate,
        keys,
        values,
        q_norm,
        k_norm,
        inv_freq,
    }: QkvHostInputs<'_>,
) -> Result<QkvAttendBuffers, Box<dyn Error>> {
    let inv_freq_bytes: Vec<u8> = inv_freq
        .iter()
        .copied()
        .flat_map(f32::to_le_bytes)
        .collect();
    Ok(QkvAttendBuffers {
        q_gate: mem.uploaded(&Bf16Dtype.encode_from_f32(q_gate))?,
        keys: mem.uploaded(&Bf16Dtype.encode_from_f32(keys))?,
        values: mem.uploaded(&Bf16Dtype.encode_from_f32(values))?,
        q_norm: mem.uploaded(&Bf16Dtype.encode_from_f32(q_norm))?,
        k_norm: mem.uploaded(&Bf16Dtype.encode_from_f32(k_norm))?,
        inv_freq: mem.uploaded(&inv_freq_bytes)?,
        page_tables: mem.uploaded(&encode_u32_bytes(&[2_u32, 0, 1]))?,
        pt_offsets: mem.uploaded(&encode_u32_bytes(&[0_u32; 11]))?,
        positions: mem.uploaded(&encode_u32_bytes(&(0_u32..11).collect::<Vec<u32>>()))?,
        prepared_q: mem.allocated(11 * 4 * 8 * 2)?,
        gate_out: mem.allocated(11 * 4 * 8 * 2)?,
        key_pages: mem.allocated(3 * 2 * 4 * 8 * 2)?,
        value_pages: mem.allocated(3 * 2 * 4 * 8 * 2)?,
        attn_out: mem.allocated(11 * 4 * 8 * 2)?,
        selected_counts: mem.uploaded(&encode_u32_bytes(&[0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1]))?,
        selected_indices: mem.uploaded(&encode_u32_bytes(&[0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1]))?,
    })
}

fn free_qkv_attend_buffers(
    device: &CudaDevice,
    QkvAttendBuffers {
        q_gate,
        keys,
        values,
        q_norm,
        k_norm,
        inv_freq,
        page_tables,
        pt_offsets,
        positions,
        prepared_q,
        gate_out,
        key_pages,
        value_pages,
        attn_out,
        selected_counts,
        selected_indices,
    }: QkvAttendBuffers,
) -> Result<(), Box<dyn Error>> {
    free_all(
        device,
        [
            selected_indices,
            selected_counts,
            attn_out,
            value_pages,
            key_pages,
            gate_out,
            prepared_q,
            positions,
            pt_offsets,
            page_tables,
            inv_freq,
            k_norm,
            q_norm,
            values,
            keys,
            q_gate,
        ],
    )
}

fn upload_indexer_fixture(
    mem: KernelCaseDeviceMemory<'_>,
) -> Result<IndexerFixtureBuffers, Box<dyn Error>> {
    let index_qk_host: Vec<f32> = (0_u16..u16::try_from(18 * 3 * 8)?)
        .map(|index| (f32::from(index % 13) - 6.0_f32) * 0.2_f32)
        .collect();
    let q_norm_host: Vec<f32> = (0_u16..8)
        .map(|index| f32::from(index) * 0.05_f32)
        .collect();
    let k_norm_host: Vec<f32> = (0_u16..8)
        .map(|index| -f32::from(index) * 0.04_f32)
        .collect();
    let inv_freq_bytes: Vec<u8> = [1.0_f32, 0.1_f32]
        .iter()
        .copied()
        .flat_map(f32::to_le_bytes)
        .collect();
    Ok(IndexerFixtureBuffers {
        index_qk: mem.uploaded(&Bf16Dtype.encode_from_f32(&index_qk_host))?,
        q_norm: mem.uploaded(&Bf16Dtype.encode_from_f32(&q_norm_host))?,
        k_norm: mem.uploaded(&Bf16Dtype.encode_from_f32(&k_norm_host))?,
        inv_freq: mem.uploaded(&inv_freq_bytes)?,
        positions: mem.uploaded(&encode_u32_bytes(&(0_u32..18).collect::<Vec<u32>>()))?,
        page_tables: mem.uploaded(&encode_u32_bytes(&[2_u32, 0, 1]))?,
        token_pt_offsets: mem.uploaded(&encode_u32_bytes(&[0_u32; 18]))?,
        indexed_queries: mem.allocated(18 * 2 * 8 * 2)?,
    })
}

fn free_indexer_fixture(
    device: &CudaDevice,
    IndexerFixtureBuffers {
        index_qk,
        q_norm,
        k_norm,
        inv_freq,
        positions,
        page_tables,
        token_pt_offsets,
        indexed_queries,
    }: IndexerFixtureBuffers,
) -> Result<(), Box<dyn Error>> {
    free_all(
        device,
        [
            indexed_queries,
            token_pt_offsets,
            page_tables,
            positions,
            inv_freq,
            k_norm,
            q_norm,
            index_qk,
        ],
    )
}

fn assert_head_dim_256_last_row_matches_f64(
    actual: &[f64],
    q_q: &[f64],
    gate_q: &[f64],
    k_q: &[f64],
    v_q: &[f64],
) {
    let head_dim = 256_usize;
    let last_start = 10_usize.saturating_mul(head_dim);
    let last_end = 11_usize.saturating_mul(head_dim);
    let q_row = q_q.get(last_start..last_end).unwrap_or_default();
    let gate_row = gate_q.get(last_start..last_end).unwrap_or_default();
    let scale = 1.0_f64 / 256.0_f64.sqrt();
    let scores: Vec<f64> = (0_usize..11)
        .map(|pos| {
            let start = pos.saturating_mul(head_dim);
            let end = start.saturating_add(head_dim);
            let k_row = k_q.get(start..end).unwrap_or_default();
            q_row
                .iter()
                .zip(k_row)
                .map(|(&lhs, &rhs)| lhs * rhs)
                .sum::<f64>()
                * scale
        })
        .collect();
    let max_score = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let weights: Vec<f64> = scores.iter().map(|&sc| (sc - max_score).exp()).collect();
    let weight_sum: f64 = weights.iter().sum();

    let mut max_diff = 0.0_f64;
    for (col, (&act, &gate_val)) in actual
        .get(last_start..last_end)
        .unwrap_or_default()
        .iter()
        .zip(gate_row)
        .enumerate()
    {
        let attended: f64 = weights
            .iter()
            .enumerate()
            .map(|(pos, &wt)| {
                let idx = pos.saturating_mul(head_dim).saturating_add(col);
                wt * v_q.get(idx).copied().unwrap_or(0.0)
            })
            .sum::<f64>()
            / weight_sum;
        let expected = attended * (1.0_f64 / (1.0_f64 + (-gate_val).exp()));
        max_diff = max_diff.max((act - expected).abs());
    }
    assert!(max_diff < 2e-2_f64, "head_dim=256 max_diff={max_diff}");
}

struct QkvHostInputs<'host> {
    q_gate: &'host [f32],
    keys: &'host [f32],
    values: &'host [f32],
    q_norm: &'host [f32],
    k_norm: &'host [f32],
    inv_freq: &'host [f32],
}

struct IndexerFixtureBuffers {
    index_qk: CudaDeviceAllocation,
    q_norm: CudaDeviceAllocation,
    k_norm: CudaDeviceAllocation,
    inv_freq: CudaDeviceAllocation,
    positions: CudaDeviceAllocation,
    page_tables: CudaDeviceAllocation,
    token_pt_offsets: CudaDeviceAllocation,
    indexed_queries: CudaDeviceAllocation,
}

struct QkvAttendBuffers {
    q_gate: CudaDeviceAllocation,
    keys: CudaDeviceAllocation,
    values: CudaDeviceAllocation,
    q_norm: CudaDeviceAllocation,
    k_norm: CudaDeviceAllocation,
    inv_freq: CudaDeviceAllocation,
    page_tables: CudaDeviceAllocation,
    pt_offsets: CudaDeviceAllocation,
    positions: CudaDeviceAllocation,
    prepared_q: CudaDeviceAllocation,
    gate_out: CudaDeviceAllocation,
    key_pages: CudaDeviceAllocation,
    value_pages: CudaDeviceAllocation,
    attn_out: CudaDeviceAllocation,
    selected_counts: CudaDeviceAllocation,
    selected_indices: CudaDeviceAllocation,
}

struct IndexerCompressionRun<'dev> {
    index_qk: &'dev CudaDeviceRegion,
    k_norm: &'dev CudaDeviceRegion,
    inv_freq: &'dev CudaDeviceRegion,
    page_tables: &'dev CudaDeviceRegion,
}

struct IndexerCompressionOutput {
    compressed_pages_dev: CudaDeviceAllocation,
    tail_values: Vec<f64>,
    page_values: Vec<f64>,
}

struct PreparedQkReference {
    q_ref: Vec<f64>,
    k_ref: Vec<f64>,
}

struct QsaReferenceInputs<'data> {
    q_prepared: &'data [f64],
    gate_rows: &'data [f64],
    k_prepared: &'data [f64],
    v_rounded: &'data [f64],
    selected_groups: &'data [u32],
    position: u32,
}

#[test]
fn qsa_indexer_compression_chunked_invariance_and_sparse_budget_selection_are_exact() {
    let kernels = KernelFamilies::load(CudaDevice::open_only_visible().unwrap()).unwrap();
    let device = kernels.device();
    let stream = CudaStream::new(device).unwrap();
    let mem = KernelCaseDeviceMemory { device };
    let fixture = upload_indexer_fixture(mem).unwrap();

    kernels
        .qwen4_sparse_attention()
        .launch_on_stream(
            device,
            &stream,
            &Qwen4SparseAttentionLaunch::PrepareIndexQueries(PrepareIndexQueries {
                index_qk_rows: *fixture.index_qk,
                query_norm_weight: *fixture.q_norm,
                rotary_inv_freq: *fixture.inv_freq,
                token_positions: *fixture.positions,
                epsilon: 1e-6_f64,
                indexer_query_head_count: NonZeroU32::new(2).unwrap(),
                indexer_head_dim: NonZeroU32::new(8).unwrap(),
                rotary_dim: NonZeroU32::new(4).unwrap(),
                token_count: NonZeroU32::new(18).unwrap(),
                prepared_indexer_queries: *fixture.indexed_queries,
            }),
            DependentLaunch::AtCompletion,
        )
        .unwrap();

    let comp_inputs = IndexerCompressionRun {
        index_qk: &fixture.index_qk,
        k_norm: &fixture.k_norm,
        inv_freq: &fixture.inv_freq,
        page_tables: &fixture.page_tables,
    };
    let qsa = kernels.qwen4_sparse_attention();
    let full = run_indexer_compression(device, &stream, qsa, &comp_inputs, &[18]).unwrap();
    let chunked =
        run_indexer_compression(device, &stream, qsa, &comp_inputs, &[5, 3, 1, 6, 3]).unwrap();
    assert_eq!(chunked.page_values, full.page_values);
    assert_eq!(chunked.tail_values, full.tail_values);

    let selected_counts_dev = mem.allocated(18 * 4).unwrap();
    let selected_indices_dev = mem.allocated(18 * 2 * 4).unwrap();
    qsa.launch_on_stream(
        device,
        &stream,
        &Qwen4SparseAttentionLaunch::ScoreAndSelectKeyBlocks(ScoreAndSelectKeyBlocks {
            prepared_indexer_queries: *fixture.indexed_queries,
            compressed_key_pages: *full.compressed_pages_dev,
            page_tables: *fixture.page_tables,
            token_page_table_offsets: *fixture.token_pt_offsets,
            token_positions: *fixture.positions,
            indexer_query_head_count: NonZeroU32::new(2).unwrap(),
            indexer_head_dim: NonZeroU32::new(8).unwrap(),
            compress_ratio: NonZeroU32::new(4).unwrap(),
            key_block_budget: NonZeroU32::new(2).unwrap(),
            key_blocks_per_page: NonZeroU32::new(2).unwrap(),
            compressed_key_page_stride_elements: NonZeroU32::new(16).unwrap(),
            page_count: NonZeroU32::new(3).unwrap(),
            token_count: NonZeroU32::new(18).unwrap(),
            selected_key_block_counts: *selected_counts_dev,
            selected_key_block_indices: *selected_indices_dev,
            kv_position_offset: 0,
        }),
        DependentLaunch::AtCompletion,
    )
    .unwrap();
    stream.synchronize(device).unwrap();

    let counts = mem.downloaded_u32s(&selected_counts_dev).unwrap();
    let indices = mem.downloaded_u32s(&selected_indices_dev).unwrap();
    assert_eq!(
        (counts.first().copied(), counts.get(3).copied()),
        (Some(0), Some(1))
    );
    assert_eq!(
        (counts.get(7).copied(), counts.get(17).copied()),
        (Some(2), Some(2))
    );
    assert!(indices.get(34).unwrap() < indices.get(35).unwrap());

    free_all(
        device,
        [
            chunked.compressed_pages_dev,
            full.compressed_pages_dev,
            selected_indices_dev,
            selected_counts_dev,
        ],
    )
    .unwrap();
    free_indexer_fixture(device, fixture).unwrap();
    stream.destroy(device).unwrap();
    kernels.unload().unwrap().close().unwrap();
    assert!(CudaDevice::verify_only_visible_released().is_ok());
}

#[test]
fn qsa_prep_qkv_and_sparse_attend_with_causal_tail_matches_f64_reference() {
    let kernels = KernelFamilies::load(CudaDevice::open_only_visible().unwrap()).unwrap();
    let device = kernels.device();
    let stream = CudaStream::new(device).unwrap();
    let mem = KernelCaseDeviceMemory { device };

    let q_gate_host: Vec<f32> = (0_u16..u16::try_from(11 * 4 * 16).unwrap())
        .map(|index| (f32::from(index % 11) - 5.0_f32) * 0.2_f32)
        .collect();
    let keys_host: Vec<f32> = (0_u16..u16::try_from(11 * 2 * 8).unwrap())
        .map(|index| (f32::from(index % 9) - 4.0_f32) * 0.25_f32)
        .collect();
    let values_host: Vec<f32> = (0_u16..u16::try_from(11 * 2 * 8).unwrap())
        .map(|index| (f32::from(index % 7) - 3.0_f32) * 0.3_f32)
        .collect();
    let q_norm_host: Vec<f32> = (0_u16..8)
        .map(|index| f32::from(index) * 0.05_f32)
        .collect();
    let k_norm_host: Vec<f32> = (0_u16..8)
        .map(|index| -f32::from(index) * 0.03_f32)
        .collect();
    let inv_freq_host = [1.0_f32, 0.25_f32];
    let bufs = upload_qkv_attend_buffers(
        mem,
        QkvHostInputs {
            q_gate: &q_gate_host,
            keys: &keys_host,
            values: &values_host,
            q_norm: &q_norm_host,
            k_norm: &k_norm_host,
            inv_freq: &inv_freq_host,
        },
    )
    .unwrap();

    for launch in build_qkv_and_attend_launches(&bufs) {
        kernels
            .qwen4_sparse_attention()
            .launch_on_stream(device, &stream, &launch, DependentLaunch::AtCompletion)
            .unwrap();
    }
    stream.synchronize(device).unwrap();

    let attn_actual = mem.downloaded(&bufs.attn_out, &Bf16Dtype).unwrap();
    let gate_actual = mem.downloaded(&bufs.gate_out, &Bf16Dtype).unwrap();
    let PreparedQkReference { q_ref, k_ref } = reference_prepared_q_and_k(
        &Bf16Rounding::rounded_values(&q_gate_host).unwrap(),
        &Bf16Rounding::rounded_values(&keys_host).unwrap(),
        &Bf16Rounding::rounded_values(&q_norm_host).unwrap(),
        &Bf16Rounding::rounded_values(&k_norm_host).unwrap(),
        &inv_freq_host,
    );
    let token10_ref = reference_sparse_attention_token(QsaReferenceInputs {
        q_prepared: &q_ref,
        gate_rows: &gate_actual,
        k_prepared: &k_ref,
        v_rounded: &Bf16Rounding::rounded_values(&values_host).unwrap(),
        selected_groups: &[1_u32],
        position: 10,
    });
    let max_diff = attn_actual
        .get(10 * 32..11 * 32)
        .unwrap()
        .iter()
        .zip(token10_ref.iter())
        .map(|(&actual, &expected)| (actual - expected).abs())
        .fold(0.0_f64, f64::max);
    assert!(max_diff < 2e-2_f64, "max_diff={max_diff}");

    free_qkv_attend_buffers(device, bufs).unwrap();
    stream.destroy(device).unwrap();
    kernels.unload().unwrap().close().unwrap();
    assert!(CudaDevice::verify_only_visible_released().is_ok());
}

#[test]
fn qsa_sparse_attend_head_dim_256_fast_path_matches_f64_reference() {
    let kernels = KernelFamilies::load(CudaDevice::open_only_visible().unwrap()).unwrap();
    let device = kernels.device();
    let stream = CudaStream::new(device).unwrap();
    let mem = KernelCaseDeviceMemory { device };

    let head_dim = 256_usize;
    let tokens = 11_usize;
    let q_host: Vec<f32> = (0_u32..u32::try_from(tokens * head_dim).unwrap())
        .map(|idx| (f32::from(u16::try_from(idx % 17).unwrap()) - 8.0_f32) * 0.08_f32)
        .collect();
    let gate_host: Vec<f32> = (0_u32..u32::try_from(tokens * head_dim).unwrap())
        .map(|idx| (f32::from(u16::try_from(idx % 13).unwrap()) - 6.0_f32) * 0.1_f32)
        .collect();
    let k_page_host: Vec<f32> = (0_u32..u32::try_from(16 * head_dim).unwrap())
        .map(|idx| (f32::from(u16::try_from(idx % 19).unwrap()) - 9.0_f32) * 0.07_f32)
        .collect();
    let v_page_host: Vec<f32> = (0_u32..u32::try_from(16 * head_dim).unwrap())
        .map(|idx| (f32::from(u16::try_from(idx % 11).unwrap()) - 5.0_f32) * 0.12_f32)
        .collect();

    let q_dev = mem.uploaded(&Bf16Dtype.encode_from_f32(&q_host)).unwrap();
    let gate_dev = mem
        .uploaded(&Bf16Dtype.encode_from_f32(&gate_host))
        .unwrap();
    let k_pages = mem
        .uploaded(&Bf16Dtype.encode_from_f32(&k_page_host))
        .unwrap();
    let v_pages = mem
        .uploaded(&Bf16Dtype.encode_from_f32(&v_page_host))
        .unwrap();
    let page_tables = mem.uploaded(&encode_u32_bytes(&[0_u32])).unwrap();
    let pt_offsets = mem.uploaded(&encode_u32_bytes(&[0_u32; 11])).unwrap();
    let positions = mem
        .uploaded(&encode_u32_bytes(&(0_u32..11).collect::<Vec<u32>>()))
        .unwrap();
    let selected_counts = mem
        .uploaded(&encode_u32_bytes(&[0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1]))
        .unwrap();
    let selected_indices = mem.uploaded(&encode_u32_bytes(&[0_u32; 11])).unwrap();
    let out_dev = mem.allocated(tokens * head_dim * 2).unwrap();

    kernels
        .qwen4_sparse_attention()
        .launch_on_stream(
            device,
            &stream,
            &Qwen4SparseAttentionLaunch::SparseAttendAndGate(SparseAttendAndGate {
                prepared_queries: *q_dev,
                attention_gate_rows: *gate_dev,
                key_pages: *k_pages,
                value_pages: *v_pages,
                page_tables: *page_tables,
                token_page_table_offsets: *pt_offsets,
                token_positions: *positions,
                selected_key_block_counts: *selected_counts,
                selected_key_block_indices: *selected_indices,
                split_k_scratch: *out_dev,
                query_head_count: NonZeroU32::MIN,
                kv_head_count: NonZeroU32::MIN,
                head_dim: NonZeroU32::new(256).unwrap(),
                compress_ratio: NonZeroU32::new(8).unwrap(),
                key_block_budget: NonZeroU32::MIN,
                tokens_per_page: NonZeroU32::new(16).unwrap(),
                kv_page_stride_elements: NonZeroU32::new(4096).unwrap(),
                page_count: NonZeroU32::MIN,
                token_count: NonZeroU32::new(11).unwrap(),
                attention_output: *out_dev,
                kv_position_offset: 0,
            }),
            DependentLaunch::AtCompletion,
        )
        .unwrap();
    stream.synchronize(device).unwrap();

    let actual = mem.downloaded(&out_dev, &Bf16Dtype).unwrap();
    assert_head_dim_256_last_row_matches_f64(
        &actual,
        &Bf16Rounding::rounded_values(&q_host).unwrap(),
        &Bf16Rounding::rounded_values(&gate_host).unwrap(),
        &Bf16Rounding::rounded_values(&k_page_host).unwrap(),
        &Bf16Rounding::rounded_values(&v_page_host).unwrap(),
    );

    free_all(
        device,
        [
            out_dev,
            selected_indices,
            selected_counts,
            positions,
            pt_offsets,
            page_tables,
            v_pages,
            k_pages,
            gate_dev,
            q_dev,
        ],
    )
    .unwrap();
    stream.destroy(device).unwrap();
    kernels.unload().unwrap().close().unwrap();
    assert!(CudaDevice::verify_only_visible_released().is_ok());
}

#[test]
fn qsa_sparse_attend_split_k_and_warp_merge_propagate_nan_from_poisoned_group() {
    let kernels = KernelFamilies::load(CudaDevice::open_only_visible().unwrap()).unwrap();
    let device = kernels.device();
    let stream = CudaStream::new(device).unwrap();
    let mem = KernelCaseDeviceMemory { device };

    let query_heads = 8_usize;
    let head_dim = 256_usize;
    let q_host = vec![0.25_f32; query_heads * head_dim];
    let gate_host = vec![0.5_f32; query_heads * head_dim];
    let mut k_page_host = vec![0.1_f32; 16 * head_dim];
    *k_page_host.first_mut().unwrap() = f32::NAN;
    let v_page_host = vec![0.2_f32; 16 * head_dim];

    let q_dev = mem.uploaded(&Bf16Dtype.encode_from_f32(&q_host)).unwrap();
    let gate_dev = mem
        .uploaded(&Bf16Dtype.encode_from_f32(&gate_host))
        .unwrap();
    let k_pages = mem
        .uploaded(&Bf16Dtype.encode_from_f32(&k_page_host))
        .unwrap();
    let v_pages = mem
        .uploaded(&Bf16Dtype.encode_from_f32(&v_page_host))
        .unwrap();
    let page_tables = mem.uploaded(&encode_u32_bytes(&[0_u32])).unwrap();
    let pt_offsets = mem.uploaded(&encode_u32_bytes(&[0_u32])).unwrap();
    let positions = mem.uploaded(&encode_u32_bytes(&[10_u32])).unwrap();
    let selected_counts = mem.uploaded(&encode_u32_bytes(&[1_u32])).unwrap();
    let selected_indices = mem.uploaded(&encode_u32_bytes(&[0_u32])).unwrap();
    let split_k_scratch = mem
        .allocated(query_heads * 4 * 260 * size_of::<f32>())
        .unwrap();
    let out_dev = mem
        .allocated(query_heads * head_dim * size_of::<u16>())
        .unwrap();

    for compress_ratio in [4_u32, 8_u32] {
        kernels
            .qwen4_sparse_attention()
            .launch_on_stream(
                device,
                &stream,
                &Qwen4SparseAttentionLaunch::SparseAttendAndGate(SparseAttendAndGate {
                    prepared_queries: *q_dev,
                    attention_gate_rows: *gate_dev,
                    key_pages: *k_pages,
                    value_pages: *v_pages,
                    page_tables: *page_tables,
                    token_page_table_offsets: *pt_offsets,
                    token_positions: *positions,
                    selected_key_block_counts: *selected_counts,
                    selected_key_block_indices: *selected_indices,
                    split_k_scratch: *split_k_scratch,
                    query_head_count: NonZeroU32::new(8).unwrap(),
                    kv_head_count: NonZeroU32::MIN,
                    head_dim: NonZeroU32::new(256).unwrap(),
                    compress_ratio: NonZeroU32::new(compress_ratio).unwrap(),
                    key_block_budget: NonZeroU32::MIN,
                    tokens_per_page: NonZeroU32::new(16).unwrap(),
                    kv_page_stride_elements: NonZeroU32::new(4096).unwrap(),
                    page_count: NonZeroU32::MIN,
                    token_count: NonZeroU32::MIN,
                    attention_output: *out_dev,
                    kv_position_offset: 0,
                }),
                DependentLaunch::AtCompletion,
            )
            .unwrap();
        stream.synchronize(device).unwrap();

        let actual = mem.downloaded(&out_dev, &Bf16Dtype).unwrap();
        assert!(actual.iter().all(|value| value.is_nan()));
    }

    free_all(
        device,
        [
            out_dev,
            split_k_scratch,
            selected_indices,
            selected_counts,
            positions,
            pt_offsets,
            page_tables,
            v_pages,
            k_pages,
            gate_dev,
            q_dev,
        ],
    )
    .unwrap();
    stream.destroy(device).unwrap();
    kernels.unload().unwrap().close().unwrap();
    assert!(CudaDevice::verify_only_visible_released().is_ok());
}
