use std::error::Error;
use std::num::NonZeroU32;

use mist_cuda_dependent_launch::dependent_launch::DependentLaunch;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_device_allocation::CudaDeviceAllocation;
use mist_cuda_driver_api::cuda_stream::CudaStream;
use mist_cuda_qwen4_sparse_attention_kernels::compress_index_keys::CompressIndexKeys;
use mist_cuda_qwen4_sparse_attention_kernels::constants::QWEN4_SPARSE_ATTENTION_GQA8_SPLIT_K;
use mist_cuda_qwen4_sparse_attention_kernels::constants::QWEN4_SPARSE_ATTENTION_GQA8_SPLIT_K_STRIDE_ELEMENTS;
use mist_cuda_qwen4_sparse_attention_kernels::qwen4_sparse_attention_kernels::Qwen4SparseAttentionKernels;
use mist_cuda_qwen4_sparse_attention_kernels::qwen4_sparse_attention_kernels_error::Qwen4SparseAttentionKernelsError;
use mist_cuda_qwen4_sparse_attention_kernels::qwen4_sparse_attention_launch::Qwen4SparseAttentionLaunch;
use mist_cuda_qwen4_sparse_attention_kernels::score_and_select_key_blocks::ScoreAndSelectKeyBlocks;
use mist_cuda_qwen4_sparse_attention_kernels::sparse_attend_and_gate::SparseAttendAndGate;

const QUERY_HEADS: usize = 16;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 256;
const TOKENS_PER_PAGE: usize = 16;
const GQA8_PAGE_COUNT: usize = 4;
const GQA8_BUDGET: usize = 8;
const BATCH_TOKENS: usize = 3;
const COMPRESS_RATIO: usize = 4;

const INDEX_HEADS: usize = 4;
const INDEX_HEAD_DIM: usize = 128;
const INDEX_GROUPS_PER_PAGE: usize = 4;
const INDEX_PAGE_COUNT: usize = 8;
const INDEX_BUDGET: usize = 6;
const PREFILL_TOKENS: usize = 13;

const fn nz(value: u32) -> NonZeroU32 {
    match NonZeroU32::new(value) {
        Some(non_zero) => non_zero,
        None => NonZeroU32::MIN,
    }
}

fn bf16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF_u32.wrapping_add(lsb));
    u16::try_from((rounded >> 16) & 0xFFFF).unwrap_or(0)
}

fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

fn encode_bf16_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|&value| bf16_bits(value).to_le_bytes())
        .collect()
}

fn encode_u32_bytes(values: &[u32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|&value| value.to_le_bytes())
        .collect()
}

fn decode_bf16_bits(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .copied()
        .map(u16::from_le_bytes)
        .collect()
}

fn decode_u32_words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect()
}

fn alloc_with_bytes(
    device: &CudaDevice,
    bytes: &[u8],
) -> Result<CudaDeviceAllocation, Box<dyn Error>> {
    let allocation = device.allocate_memory(bytes.len().max(16))?;
    device.copy_to_device(&allocation, 0, bytes)?;
    Ok(allocation)
}

fn deterministic_value(seed: usize) -> f32 {
    let seed_u64 = u64::try_from(seed).unwrap_or(0);
    let mixed = seed_u64
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    let bucket = u16::try_from((mixed >> 40) & 0x3FF).unwrap_or(0);
    let centered = (f32::from(bucket) / 512.0_f32) - 1.0_f32;
    centered * 0.25_f32
}

fn kv_entry_base(page_table: &[u32], kv_head: usize, pos: usize) -> usize {
    let page =
        usize::try_from(page_table.get(pos / TOKENS_PER_PAGE).copied().unwrap_or(0)).unwrap_or(0);
    let slot = pos % TOKENS_PER_PAGE;
    page.saturating_mul(KV_HEADS)
        .saturating_add(kv_head)
        .saturating_mul(TOKENS_PER_PAGE)
        .saturating_add(slot)
        .saturating_mul(HEAD_DIM)
}

fn f64_to_bf16_f32(value: f64) -> f32 {
    let bits = value.to_bits();
    let sign = u32::try_from((bits >> 63) & 1).unwrap_or(0);
    let exp = i32::try_from((bits >> 52) & 0x7FF).unwrap_or(0);
    let mantissa = bits & 0x000F_FFFF_FFFF_FFFF;
    if exp == 0 {
        return f32::from_bits(sign << 31);
    }
    let f32_exp = exp.saturating_sub(1023).saturating_add(127);
    let clamped_exp = u32::try_from(f32_exp.clamp(0, 255)).unwrap_or(0);
    let f32_mant = u32::try_from(mantissa >> 29).unwrap_or(0);
    let approx_f32 = f32::from_bits((sign << 31) | (clamped_exp << 23) | f32_mant);
    bf16_to_f32(bf16_bits(approx_f32))
}

fn reference_attend_head(
    &ReferenceAttendInput {
        query,
        gate,
        key_pages,
        value_pages,
        kv_head,
        page_table,
        selected_groups,
        query_position,
    }: &ReferenceAttendInput<'_>,
) -> Vec<f32> {
    let scale = 1.0_f64 / f64::from(u32::try_from(HEAD_DIM).unwrap_or(1)).sqrt();
    let mut positions: Vec<usize> = selected_groups
        .iter()
        .flat_map(|&group| {
            let start = usize::try_from(group)
                .unwrap_or(0)
                .saturating_mul(COMPRESS_RATIO);
            start..start.saturating_add(COMPRESS_RATIO)
        })
        .collect();
    let tail_start =
        (query_position.saturating_add(1) / COMPRESS_RATIO).saturating_mul(COMPRESS_RATIO);
    for pos in tail_start..=query_position {
        positions.push(pos);
    }

    let scores: Vec<f64> = positions
        .iter()
        .map(|&pos| {
            let base = kv_entry_base(page_table, kv_head, pos);
            let key = key_pages
                .get(base..base.saturating_add(HEAD_DIM))
                .unwrap_or(&[]);
            let dot: f64 = query
                .iter()
                .zip(key)
                .map(|(&query_bits, &key_bits)| {
                    f64::from(bf16_to_f32(query_bits)) * f64::from(bf16_to_f32(key_bits))
                })
                .sum();
            dot * scale
        })
        .collect();
    let max_score = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let weights: Vec<f64> = scores
        .iter()
        .map(|&score| (score - max_score).exp())
        .collect();
    let weight_sum: f64 = weights.iter().sum();

    (0..HEAD_DIM)
        .map(|col| {
            let weighted: f64 = positions
                .iter()
                .zip(&weights)
                .map(|(&pos, &weight)| {
                    let val_bits = value_pages
                        .get(kv_entry_base(page_table, kv_head, pos).saturating_add(col))
                        .copied()
                        .unwrap_or(0);
                    weight * f64::from(bf16_to_f32(val_bits))
                })
                .sum();
            let attended = f64::from(f64_to_bf16_f32(weighted / weight_sum));
            let gate_bits = gate.get(col).copied().unwrap_or(0);
            let gate_val = f64::from(bf16_to_f32(gate_bits));
            let sigmoid = 1.0_f64 / (1.0_f64 + (-gate_val).exp());
            f64_to_bf16_f32(attended * sigmoid)
        })
        .collect()
}

fn build_gqa8_test_data() -> Gqa8TestData {
    let q_f32: Vec<f32> = (0..BATCH_TOKENS
        .saturating_mul(QUERY_HEADS)
        .saturating_mul(HEAD_DIM))
        .map(|idx| deterministic_value(idx.saturating_add(17)))
        .collect();
    let gate_f32: Vec<f32> = (0..BATCH_TOKENS
        .saturating_mul(QUERY_HEADS)
        .saturating_mul(HEAD_DIM))
        .map(|idx| deterministic_value(idx.saturating_add(10_003)))
        .collect();
    let kv_len = GQA8_PAGE_COUNT
        .saturating_mul(KV_HEADS)
        .saturating_mul(TOKENS_PER_PAGE)
        .saturating_mul(HEAD_DIM);
    let k_f32: Vec<f32> = (0..kv_len)
        .map(|idx| deterministic_value(idx.saturating_add(20_011)))
        .collect();
    let v_f32: Vec<f32> = (0..kv_len)
        .map(|idx| deterministic_value(idx.saturating_add(50_021)))
        .collect();

    Gqa8TestData {
        q_bits: q_f32.iter().map(|&val| bf16_bits(val)).collect(),
        gate_bits: gate_f32.iter().map(|&val| bf16_bits(val)).collect(),
        k_bits: k_f32.iter().map(|&val| bf16_bits(val)).collect(),
        v_bits: v_f32.iter().map(|&val| bf16_bits(val)).collect(),
        page_table: vec![2_u32, 0, 3, 1],
        pt_offsets: vec![0_u32, 0, 0],
        positions: vec![29_u32, 0, 35],
        selected_counts: vec![5_u32, 0, 7],
        selected_indices: vec![
            0_u32, 1, 2, 4, 6, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 7, 0,
        ],
        q_f32,
        gate_f32,
        k_f32,
        v_f32,
    }
}

fn assert_batched_gqa8_matches_reference(
    Gqa8TestData {
        q_bits,
        gate_bits,
        k_bits,
        v_bits,
        page_table,
        positions,
        selected_counts,
        selected_indices,
        ..
    }: &Gqa8TestData,
    batched_bits: &[u16],
) {
    for token in 0..BATCH_TOKENS {
        let count = usize::try_from(selected_counts.get(token).copied().unwrap_or(0)).unwrap_or(0);
        let group_start = token.saturating_mul(GQA8_BUDGET);
        let groups = selected_indices
            .get(group_start..group_start.saturating_add(count))
            .unwrap_or(&[]);
        let query_position =
            usize::try_from(positions.get(token).copied().unwrap_or(0)).unwrap_or(0);
        for q_head in 0..QUERY_HEADS {
            let base = token
                .saturating_mul(QUERY_HEADS)
                .saturating_add(q_head)
                .saturating_mul(HEAD_DIM);
            let expected = reference_attend_head(&ReferenceAttendInput {
                query: q_bits
                    .get(base..base.saturating_add(HEAD_DIM))
                    .unwrap_or(&[]),
                gate: gate_bits
                    .get(base..base.saturating_add(HEAD_DIM))
                    .unwrap_or(&[]),
                key_pages: k_bits,
                value_pages: v_bits,
                kv_head: q_head / 8,
                page_table,
                selected_groups: groups,
                query_position,
            });
            for (col, &exp) in expected.iter().enumerate() {
                let got_bits = batched_bits
                    .get(base.saturating_add(col))
                    .copied()
                    .unwrap_or(0);
                let got = bf16_to_f32(got_bits);
                assert!(
                    (got - exp).abs() <= 2e-2_f32,
                    "token={token} head={q_head} col={col}: got={got} expected={exp}"
                );
            }
        }
    }
}

fn verify_compressed_groups_and_tail(
    device: &CudaDevice,
    comp_pages_buf: &CudaDeviceAllocation,
    tail_buf: &CudaDeviceAllocation,
    qk_f32: &[f32],
    qk_width: usize,
) -> Result<(), Box<dyn Error>> {
    let mut comp_bytes = vec![
        0_u8;
        INDEX_PAGE_COUNT
            .saturating_mul(INDEX_GROUPS_PER_PAGE)
            .saturating_mul(INDEX_HEAD_DIM)
            .saturating_mul(size_of::<u16>())
    ];
    device.copy_from_device(comp_pages_buf, 0, &mut comp_bytes)?;
    let comp_bits = decode_bf16_bits(&comp_bytes);
    for group in 0..3_usize {
        let start = group.saturating_mul(INDEX_HEAD_DIM);
        let slice = comp_bits
            .get(start..start.saturating_add(INDEX_HEAD_DIM))
            .unwrap_or(&[]);
        if !slice.iter().all(|&bits| bf16_to_f32(bits).is_finite())
            || !slice.iter().any(|&bits| bf16_to_f32(bits) != 0.0_f32)
        {
            return Err("compressed key group must be finite and non-zero".into());
        }
    }

    let mut tail_bytes = vec![0_u8; 3_usize.saturating_mul(INDEX_HEAD_DIM).saturating_mul(2)];
    device.copy_from_device(tail_buf, 0, &mut tail_bytes)?;
    let tail_bits = decode_bf16_bits(&tail_bytes);
    for tail_idx in 0..3_usize {
        let token_step = PREFILL_TOKENS.saturating_sub(3).saturating_add(tail_idx);
        let expected_base = token_step
            .saturating_mul(qk_width)
            .saturating_add(INDEX_HEADS.saturating_mul(INDEX_HEAD_DIM));
        for col in 0..INDEX_HEAD_DIM {
            let actual_bits = tail_bits
                .get(tail_idx.saturating_mul(INDEX_HEAD_DIM).saturating_add(col))
                .copied()
                .unwrap_or(0);
            let expected_val = qk_f32
                .get(expected_base.saturating_add(col))
                .copied()
                .unwrap_or(0.0_f32);
            if actual_bits != bf16_bits(expected_val) {
                return Err("trailing tail state must match last 3 raw indexer keys".into());
            }
        }
    }
    Ok(())
}

fn verify_parallel_compression(
    device: &CudaDevice,
    stream: &CudaStream,
    kernels: &Qwen4SparseAttentionKernels,
    comp_pages_buf: &CudaDeviceAllocation,
    page_tables_region: CudaDeviceRegion,
) -> Result<(), Box<dyn Error>> {
    let qk_width = INDEX_HEADS.saturating_add(1).saturating_mul(INDEX_HEAD_DIM);
    let qk_f32: Vec<f32> = (0..PREFILL_TOKENS.saturating_mul(qk_width))
        .map(|idx| deterministic_value(idx.saturating_add(101)))
        .collect();
    let k_norm_f32 = vec![0.0_f32; INDEX_HEAD_DIM];
    let inv_freq_f32 = vec![0.0_f32; INDEX_HEAD_DIM / 2];
    let init_tail_f32: Vec<f32> = (0..3_usize.saturating_mul(INDEX_HEAD_DIM))
        .map(|idx| deterministic_value(idx.saturating_add(9_001)))
        .collect();

    let qk_buf = alloc_with_bytes(device, &encode_bf16_bytes(&qk_f32))?;
    let k_norm_buf = alloc_with_bytes(device, &encode_bf16_bytes(&k_norm_f32))?;
    let inv_freq_bytes: Vec<u8> = inv_freq_f32
        .iter()
        .flat_map(|val| val.to_le_bytes())
        .collect();
    let inv_freq_buf = alloc_with_bytes(device, &inv_freq_bytes)?;
    let tail_buf = alloc_with_bytes(device, &encode_bf16_bytes(&init_tail_f32))?;
    let seq_slots_buf = alloc_with_bytes(device, &encode_u32_bytes(&[0]))?;
    let seq_pt_offsets_buf = alloc_with_bytes(device, &encode_u32_bytes(&[0]))?;
    let seq_starts_buf = alloc_with_bytes(device, &encode_u32_bytes(&[0]))?;
    let seq_counts_buf = alloc_with_bytes(device, &encode_u32_bytes(&[13]))?;
    let seq_past_buf = alloc_with_bytes(device, &encode_u32_bytes(&[2]))?;

    kernels.launch_on_stream(
        device,
        stream,
        &Qwen4SparseAttentionLaunch::CompressIndexKeys(CompressIndexKeys {
            index_qk_rows: qk_buf.region,
            key_norm_weight: k_norm_buf.region,
            rotary_inv_freq: inv_freq_buf.region,
            epsilon: 1e-6_f64,
            compression_tail_states: tail_buf.region,
            compressed_key_pages: comp_pages_buf.region,
            page_tables: page_tables_region,
            sequence_slots: seq_slots_buf.region,
            sequence_page_table_offsets: seq_pt_offsets_buf.region,
            sequence_token_starts: seq_starts_buf.region,
            sequence_token_counts: seq_counts_buf.region,
            sequence_past_lengths: seq_past_buf.region,
            indexer_query_head_count: nz(4),
            indexer_head_dim: nz(128),
            rotary_dim: nz(128),
            compress_ratio: nz(4),
            key_blocks_per_page: nz(4),
            compressed_key_page_stride_elements: nz(512),
            page_count: nz(8),
            slot_count: nz(1),
            sequence_count: nz(1),
            total_token_count: nz(13),
            defer_tail_update: false,
            kv_position_offset: 0,
        }),
        DependentLaunch::AtCompletion,
    )?;
    stream.synchronize(device)?;

    verify_compressed_groups_and_tail(device, comp_pages_buf, &tail_buf, &qk_f32, qk_width)?;

    for alloc in [
        seq_past_buf,
        seq_counts_buf,
        seq_starts_buf,
        seq_pt_offsets_buf,
        seq_slots_buf,
        tail_buf,
        inv_freq_buf,
        k_norm_buf,
        qk_buf,
    ] {
        device.free_memory(alloc)?;
    }
    Ok(())
}

fn verify_coalesced_indexer_selection(
    device: &CudaDevice,
    stream: &CudaStream,
    kernels: &Qwen4SparseAttentionKernels,
    comp_pages_buf: &CudaDeviceAllocation,
    page_tables_region: CudaDeviceRegion,
) -> Result<(), Box<dyn Error>> {
    let total_groups = INDEX_PAGE_COUNT.saturating_mul(INDEX_GROUPS_PER_PAGE);
    let mut key_pages_f32 = vec![0.0_f32; total_groups.saturating_mul(INDEX_HEAD_DIM)];
    for group in 0..total_groups {
        let val = match group {
            25 | 10 => 2.0_f32,
            3 | 5 | 12 | 17 | 29 => 1.5_f32,
            _ => 0.1_f32,
        };
        let start = group.saturating_mul(INDEX_HEAD_DIM);
        if let Some(row) = key_pages_f32.get_mut(start..start.saturating_add(INDEX_HEAD_DIM)) {
            row.fill(val);
        }
    }
    device.copy_to_device(comp_pages_buf, 0, &encode_bf16_bytes(&key_pages_f32))?;

    let idx_q_f32 = vec![0.5_f32; INDEX_HEADS.saturating_mul(INDEX_HEAD_DIM)];
    let idx_q_buf = alloc_with_bytes(device, &encode_bf16_bytes(&idx_q_f32))?;
    let tok_table_offset_buf = alloc_with_bytes(device, &encode_u32_bytes(&[0]))?;
    let tok_pos_buf = alloc_with_bytes(device, &encode_u32_bytes(&[123]))?;
    let sel_cnt_buf = device.allocate_memory(16)?;
    let sel_idx_buf = device.allocate_memory(INDEX_BUDGET.saturating_mul(size_of::<u32>()))?;

    kernels.launch_on_stream(
        device,
        stream,
        &Qwen4SparseAttentionLaunch::ScoreAndSelectKeyBlocks(ScoreAndSelectKeyBlocks {
            prepared_indexer_queries: idx_q_buf.region,
            compressed_key_pages: comp_pages_buf.region,
            page_tables: page_tables_region,
            token_page_table_offsets: tok_table_offset_buf.region,
            token_positions: tok_pos_buf.region,
            indexer_query_head_count: nz(4),
            indexer_head_dim: nz(128),
            compress_ratio: nz(4),
            key_block_budget: nz(6),
            key_blocks_per_page: nz(4),
            compressed_key_page_stride_elements: nz(512),
            page_count: nz(8),
            token_count: nz(1),
            selected_key_block_counts: sel_cnt_buf.region,
            selected_key_block_indices: sel_idx_buf.region,
            kv_position_offset: 0,
        }),
        DependentLaunch::AtCompletion,
    )?;
    stream.synchronize(device)?;

    let mut sel_cnt_bytes = vec![0_u8; 4];
    let mut sel_idx_bytes = vec![0_u8; INDEX_BUDGET.saturating_mul(4)];
    device.copy_from_device(&sel_cnt_buf, 0, &mut sel_cnt_bytes)?;
    device.copy_from_device(&sel_idx_buf, 0, &mut sel_idx_bytes)?;
    if decode_u32_words(&sel_cnt_bytes) != vec![6_u32] {
        return Err("expected 6 selected key blocks".into());
    }
    if decode_u32_words(&sel_idx_bytes) != vec![3, 5, 10, 12, 17, 25] {
        return Err("coalesced indexer tie-breaking or sorting mismatch".into());
    }

    for alloc in [
        sel_idx_buf,
        sel_cnt_buf,
        tok_pos_buf,
        tok_table_offset_buf,
        idx_q_buf,
    ] {
        device.free_memory(alloc)?;
    }
    Ok(())
}

struct ReferenceAttendInput<'input> {
    query: &'input [u16],
    gate: &'input [u16],
    key_pages: &'input [u16],
    value_pages: &'input [u16],
    kv_head: usize,
    page_table: &'input [u32],
    selected_groups: &'input [u32],
    query_position: usize,
}

struct Gqa8TestData {
    q_bits: Vec<u16>,
    gate_bits: Vec<u16>,
    k_bits: Vec<u16>,
    v_bits: Vec<u16>,
    page_table: Vec<u32>,
    pt_offsets: Vec<u32>,
    positions: Vec<u32>,
    selected_counts: Vec<u32>,
    selected_indices: Vec<u32>,
    q_f32: Vec<f32>,
    gate_f32: Vec<f32>,
    k_f32: Vec<f32>,
    v_f32: Vec<f32>,
}

struct Gqa8DeviceBuffers {
    queries: CudaDeviceAllocation,
    gates: CudaDeviceAllocation,
    keys: CudaDeviceAllocation,
    values: CudaDeviceAllocation,
    page_tables: CudaDeviceAllocation,
    table_offsets: CudaDeviceAllocation,
    positions: CudaDeviceAllocation,
    selected_counts: CudaDeviceAllocation,
    selected_indices: CudaDeviceAllocation,
    scratch: CudaDeviceAllocation,
    tiny_scratch: CudaDeviceAllocation,
    batched_out: CudaDeviceAllocation,
    solo_out: CudaDeviceAllocation,
}

impl Gqa8DeviceBuffers {
    fn upload(
        device: &CudaDevice,
        Gqa8TestData {
            page_table,
            pt_offsets,
            positions,
            selected_counts,
            selected_indices,
            q_f32,
            gate_f32,
            k_f32,
            v_f32,
            ..
        }: &Gqa8TestData,
    ) -> Result<Self, Box<dyn Error>> {
        let scratch_bytes = BATCH_TOKENS
            .saturating_mul(QUERY_HEADS)
            .saturating_mul(usize::try_from(QWEN4_SPARSE_ATTENTION_GQA8_SPLIT_K).unwrap_or(4))
            .saturating_mul(
                usize::try_from(QWEN4_SPARSE_ATTENTION_GQA8_SPLIT_K_STRIDE_ELEMENTS).unwrap_or(260),
            )
            .saturating_mul(size_of::<f32>());
        let out_bytes = BATCH_TOKENS
            .saturating_mul(QUERY_HEADS)
            .saturating_mul(HEAD_DIM)
            .saturating_mul(size_of::<u16>());
        let solo_bytes = QUERY_HEADS
            .saturating_mul(HEAD_DIM)
            .saturating_mul(size_of::<u16>());
        Ok(Self {
            queries: alloc_with_bytes(device, &encode_bf16_bytes(q_f32))?,
            gates: alloc_with_bytes(device, &encode_bf16_bytes(gate_f32))?,
            keys: alloc_with_bytes(device, &encode_bf16_bytes(k_f32))?,
            values: alloc_with_bytes(device, &encode_bf16_bytes(v_f32))?,
            page_tables: alloc_with_bytes(device, &encode_u32_bytes(page_table))?,
            table_offsets: alloc_with_bytes(device, &encode_u32_bytes(pt_offsets))?,
            positions: alloc_with_bytes(device, &encode_u32_bytes(positions))?,
            selected_counts: alloc_with_bytes(device, &encode_u32_bytes(selected_counts))?,
            selected_indices: alloc_with_bytes(device, &encode_u32_bytes(selected_indices))?,
            scratch: device.allocate_memory(scratch_bytes)?,
            tiny_scratch: device.allocate_memory(16)?,
            batched_out: device.allocate_memory(out_bytes)?,
            solo_out: device.allocate_memory(solo_bytes)?,
        })
    }

    fn free_all(self, device: &CudaDevice) -> Result<(), Box<dyn Error>> {
        for alloc in [
            self.solo_out,
            self.batched_out,
            self.tiny_scratch,
            self.scratch,
            self.selected_indices,
            self.selected_counts,
            self.positions,
            self.table_offsets,
            self.page_tables,
            self.values,
            self.keys,
            self.gates,
            self.queries,
        ] {
            device.free_memory(alloc)?;
        }
        Ok(())
    }

    const fn make_launch(
        &self,
        scratch: CudaDeviceRegion,
        output: CudaDeviceRegion,
        token_count: NonZeroU32,
    ) -> Qwen4SparseAttentionLaunch {
        Qwen4SparseAttentionLaunch::SparseAttendAndGate(SparseAttendAndGate {
            prepared_queries: self.queries.region,
            attention_gate_rows: self.gates.region,
            key_pages: self.keys.region,
            value_pages: self.values.region,
            page_tables: self.page_tables.region,
            token_page_table_offsets: self.table_offsets.region,
            token_positions: self.positions.region,
            selected_key_block_counts: self.selected_counts.region,
            selected_key_block_indices: self.selected_indices.region,
            split_k_scratch: scratch,
            query_head_count: nz(16),
            kv_head_count: nz(2),
            head_dim: nz(256),
            compress_ratio: nz(4),
            key_block_budget: nz(8),
            tokens_per_page: nz(16),
            kv_page_stride_elements: nz(8_192),
            page_count: nz(4),
            token_count,
            attention_output: output,
            kv_position_offset: 0,
        })
    }
}

#[test]
fn qsa_gqa8_split_k_matches_reference_and_is_batch_invariant() -> Result<(), Box<dyn Error>> {
    let device = CudaDevice::open_only_visible()?;
    let stream = CudaStream::new(&device)?;
    let kernels = Qwen4SparseAttentionKernels::load(&device)?;
    let data = build_gqa8_test_data();
    let buffers = Gqa8DeviceBuffers::upload(&device, &data)?;

    let undersized = buffers.make_launch(
        buffers.tiny_scratch.region,
        buffers.batched_out.region,
        nz(3),
    );
    if !matches!(
        kernels.launch_on_stream(&device, &stream, &undersized, DependentLaunch::AtCompletion),
        Err(Qwen4SparseAttentionKernelsError::BufferArgumentRejected(_))
    ) {
        return Err("undersized split-K scratch must be rejected".into());
    }

    let batched = buffers.make_launch(buffers.scratch.region, buffers.batched_out.region, nz(3));
    kernels.launch_on_stream(&device, &stream, &batched, DependentLaunch::AtCompletion)?;
    stream.synchronize(&device)?;

    let mut batched_bytes = vec![
        0_u8;
        BATCH_TOKENS
            .saturating_mul(QUERY_HEADS)
            .saturating_mul(HEAD_DIM)
            .saturating_mul(size_of::<u16>())
    ];
    device.copy_from_device(&buffers.batched_out, 0, &mut batched_bytes)?;
    let batched_bits = decode_bf16_bits(&batched_bytes);
    assert_batched_gqa8_matches_reference(&data, &batched_bits);

    let solo = buffers.make_launch(buffers.scratch.region, buffers.solo_out.region, nz(1));
    kernels.launch_on_stream(&device, &stream, &solo, DependentLaunch::AtCompletion)?;
    stream.synchronize(&device)?;

    let mut solo_bytes = vec![
        0_u8;
        QUERY_HEADS
            .saturating_mul(HEAD_DIM)
            .saturating_mul(size_of::<u16>())
    ];
    device.copy_from_device(&buffers.solo_out, 0, &mut solo_bytes)?;
    let solo_bits = decode_bf16_bits(&solo_bytes);
    let token0_end = QUERY_HEADS.saturating_mul(HEAD_DIM);
    if solo_bits.as_slice() != batched_bits.get(..token0_end).unwrap_or(&[]) {
        return Err("solo token 0 must be bit-identical to batched token 0".into());
    }

    buffers.free_all(&device)?;
    stream.destroy(&device)?;
    kernels.unload(&device)?;
    device.close()?;
    CudaDevice::verify_only_visible_released()?;
    Ok(())
}

#[test]
fn qsa_coalesced_indexer_tie_breaking_and_parallel_key_compression_tail_update()
-> Result<(), Box<dyn Error>> {
    let device = CudaDevice::open_only_visible()?;
    let stream = CudaStream::new(&device)?;
    let kernels = Qwen4SparseAttentionKernels::load(&device)?;

    let comp_pages_buf = device.allocate_memory(
        INDEX_PAGE_COUNT
            .saturating_mul(INDEX_GROUPS_PER_PAGE)
            .saturating_mul(INDEX_HEAD_DIM)
            .saturating_mul(size_of::<u16>()),
    )?;
    device.zero_memory(&comp_pages_buf)?;

    let page_table: Vec<u32> = (0_u32..8_u32).collect();
    let pt_buf = alloc_with_bytes(&device, &encode_u32_bytes(&page_table))?;

    verify_parallel_compression(&device, &stream, &kernels, &comp_pages_buf, pt_buf.region)?;
    verify_coalesced_indexer_selection(&device, &stream, &kernels, &comp_pages_buf, pt_buf.region)?;

    device.free_memory(pt_buf)?;
    device.free_memory(comp_pages_buf)?;
    stream.destroy(&device)?;
    kernels.unload(&device)?;
    device.close()?;
    CudaDevice::verify_only_visible_released()?;
    Ok(())
}
