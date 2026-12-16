use std::error::Error;
use std::num::NonZeroU32;

use mist_cuda_dependent_launch::dependent_launch::DependentLaunch;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_device_allocation::CudaDeviceAllocation;
use mist_cuda_driver_api::cuda_stream::CudaStream;
use mist_cuda_qwen4_sparse_attention_kernels::attend_kv_ring_and_gate::AttendKvRingAndGate;
use mist_cuda_qwen4_sparse_attention_kernels::prepare_qkv_and_write_kv_pages::PrepareQkvAndWriteKvPages;
use mist_cuda_qwen4_sparse_attention_kernels::prepare_qkv_and_write_kv_ring::PrepareQkvAndWriteKvRing;
use mist_cuda_qwen4_sparse_attention_kernels::qwen4_sparse_attention_kernels::Qwen4SparseAttentionKernels;
use mist_cuda_qwen4_sparse_attention_kernels::qwen4_sparse_attention_launch::Qwen4SparseAttentionLaunch;
use mist_cuda_qwen4_sparse_attention_kernels::sparse_attend_and_gate::SparseAttendAndGate;

const TOTAL_TOKENS: usize = 24;
const RING_CAPACITY: u32 = 20;
const EFFECTIVE_WINDOW: u32 = 16;

fn deterministic_bf16_bytes(count: usize, seed: u64) -> Vec<u8> {
    let mut state = seed;
    let mut out = Vec::with_capacity(count.saturating_mul(size_of::<u16>()));
    for _ in 0..count {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let centered = (i32::try_from((state >> 53) & 0x7FF).unwrap_or(0)).saturating_sub(1_024);
        let value = f32::from(i16::try_from(centered).unwrap_or(0)) / 1_024.0_f32;
        let bf16 = u16::try_from(value.to_bits() >> 16).unwrap_or(0);
        out.extend_from_slice(&bf16.to_le_bytes());
    }
    out
}

fn bf16_to_f32_vec(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&pair| f32::from_bits(u32::from(u16::from_le_bytes(pair)) << 16))
        .collect()
}

fn upload_bytes(device: &CudaDevice, bytes: &[u8]) -> Result<CudaDeviceAllocation, Box<dyn Error>> {
    let alloc = device.allocate_memory(bytes.len())?;
    device.copy_to_device(&alloc, 0, bytes)?;
    Ok(alloc)
}

fn upload_u32_slice(
    device: &CudaDevice,
    values: &[u32],
) -> Result<CudaDeviceAllocation, Box<dyn Error>> {
    let bytes: Vec<u8> = values.iter().flat_map(|item| item.to_le_bytes()).collect();
    upload_bytes(device, &bytes)
}

fn download_bytes(
    device: &CudaDevice,
    alloc: &CudaDeviceAllocation,
) -> Result<Vec<u8>, Box<dyn Error>> {
    let mut out = vec![0_u8; alloc.byte_count];
    device.copy_from_device(alloc, 0, &mut out)?;
    Ok(out)
}

fn allocate_ring_case_buffers(
    device: &CudaDevice,
    RingCaseGeometry {
        query_heads,
        kv_heads,
        head_dim,
        rotary_dim,
        seed,
    }: RingCaseGeometry,
) -> Result<RingCaseBuffers, Box<dyn Error>> {
    let q_heads = query_heads.get() as usize;
    let kv_head_count = kv_heads.get() as usize;
    let dim = head_dim.get() as usize;
    let q_row_bytes = q_heads.saturating_mul(dim).saturating_mul(size_of::<u16>());
    let kv_row_bytes = kv_head_count
        .saturating_mul(dim)
        .saturating_mul(size_of::<u16>());
    let q_out_bytes = TOTAL_TOKENS.saturating_mul(q_row_bytes);
    let ring_bytes = (RING_CAPACITY as usize).saturating_mul(kv_row_bytes);
    let page_stride = kv_head_count.saturating_mul(16).saturating_mul(dim);

    let inv_freq: Vec<u32> = (0..(rotary_dim.get() / 2))
        .map(|idx| {
            (0.01_f32 * f32::from(u16::try_from(idx.saturating_add(1)).unwrap_or(1))).to_bits()
        })
        .collect();
    let positions_24: Vec<u32> = (0_u32..24).collect();
    let mut selected_indices = Vec::with_capacity(64);
    for _ in 0..16 {
        selected_indices.extend_from_slice(&[0_u32, 1, 2, 3]);
    }

    Ok(RingCaseBuffers {
        q_row_bytes,
        kv_row_bytes,
        page_stride,
        q_gate: upload_bytes(
            device,
            &deterministic_bf16_bytes(
                TOTAL_TOKENS
                    .saturating_mul(q_heads)
                    .saturating_mul(dim)
                    .saturating_mul(2),
                seed,
            ),
        )?,
        raw_k: upload_bytes(
            device,
            &deterministic_bf16_bytes(
                TOTAL_TOKENS
                    .saturating_mul(kv_head_count)
                    .saturating_mul(dim),
                seed.saturating_add(1),
            ),
        )?,
        raw_v: upload_bytes(
            device,
            &deterministic_bf16_bytes(
                TOTAL_TOKENS
                    .saturating_mul(kv_head_count)
                    .saturating_mul(dim),
                seed.saturating_add(2),
            ),
        )?,
        q_norm: upload_bytes(
            device,
            &deterministic_bf16_bytes(dim, seed.saturating_add(3)),
        )?,
        k_norm: upload_bytes(
            device,
            &deterministic_bf16_bytes(dim, seed.saturating_add(4)),
        )?,
        inv_freq: upload_u32_slice(device, &inv_freq)?,
        prep_q: device.allocate_memory(q_out_bytes)?,
        gate: device.allocate_memory(q_out_bytes)?,
        key_ring: device.allocate_memory(ring_bytes)?,
        val_ring: device.allocate_memory(ring_bytes)?,
        key_pages: device.allocate_memory(page_stride.saturating_mul(size_of::<u16>()))?,
        val_pages: device.allocate_memory(page_stride.saturating_mul(size_of::<u16>()))?,
        paged_out: device.allocate_memory(q_out_bytes)?,
        ring_out_before_spec: device.allocate_memory(q_out_bytes)?,
        ring_out_after_spec: device.allocate_memory(q_out_bytes)?,
        ring_out_wrapped: device.allocate_memory(q_out_bytes)?,
        ring_out_restored: device.allocate_memory(q_out_bytes)?,
        fresh_key_ring: device.allocate_memory(ring_bytes)?,
        fresh_val_ring: device.allocate_memory(ring_bytes)?,
        fresh_out: device.allocate_memory(q_out_bytes)?,
        split_k: device.allocate_memory(2 * 1024 * 1024)?,
        positions: upload_u32_slice(device, &positions_24)?,
        slots: upload_u32_slice(device, &[0_u32; TOTAL_TOKENS])?,
        pt_offsets: upload_u32_slice(device, &[0_u32; 16])?,
        page_tables: upload_u32_slice(device, &[0_u32; 4])?,
        sel_counts: upload_u32_slice(
            device,
            &(0_u32..16)
                .map(|pos| pos.saturating_add(1) / 4)
                .collect::<Vec<u32>>(),
        )?,
        sel_indices: upload_u32_slice(device, &selected_indices)?,
        start_zero: upload_u32_slice(device, &[0_u32])?,
        start_16: upload_u32_slice(device, &[16_u32])?,
    })
}

fn enqueue_paged_and_initial_ring(
    device: &CudaDevice,
    stream: &CudaStream,
    kernels: &Qwen4SparseAttentionKernels,
    RingCaseGeometry {
        query_heads,
        kv_heads,
        head_dim,
        rotary_dim,
        ..
    }: RingCaseGeometry,
    RingCaseBuffers {
        page_stride,
        q_gate,
        raw_k,
        raw_v,
        q_norm,
        k_norm,
        inv_freq,
        page_tables,
        pt_offsets,
        positions,
        prep_q,
        gate,
        key_pages,
        val_pages,
        sel_counts,
        sel_indices,
        split_k,
        paged_out,
        slots,
        key_ring,
        val_ring,
        start_zero,
        ring_out_before_spec,
        ..
    }: &RingCaseBuffers,
) -> Result<(), Box<dyn Error>> {
    let sixteen = NonZeroU32::new(EFFECTIVE_WINDOW).ok_or("nz")?;
    let twenty = NonZeroU32::new(RING_CAPACITY).ok_or("nz")?;
    let four = NonZeroU32::new(4).ok_or("nz")?;
    let page_stride_nz = NonZeroU32::new(u32::try_from(*page_stride)?).ok_or("nz")?;

    let launches = [
        Qwen4SparseAttentionLaunch::PrepareQkvAndWriteKvPages(PrepareQkvAndWriteKvPages {
            query_gate_rows: **q_gate,
            raw_keys: **raw_k,
            raw_values: **raw_v,
            query_norm_weight: **q_norm,
            key_norm_weight: **k_norm,
            rotary_inv_freq: **inv_freq,
            page_tables: **page_tables,
            token_page_table_offsets: **pt_offsets,
            token_positions: **positions,
            epsilon: 1e-6_f64,
            query_head_count: query_heads,
            kv_head_count: kv_heads,
            head_dim,
            rotary_dim,
            tokens_per_page: sixteen,
            kv_page_stride_elements: page_stride_nz,
            page_count: NonZeroU32::MIN,
            token_count: sixteen,
            prepared_queries: **prep_q,
            attention_gate_rows: **gate,
            key_pages: **key_pages,
            value_pages: **val_pages,
            kv_position_offset: 0,
        }),
        Qwen4SparseAttentionLaunch::SparseAttendAndGate(SparseAttendAndGate {
            prepared_queries: **prep_q,
            attention_gate_rows: **gate,
            key_pages: **key_pages,
            value_pages: **val_pages,
            page_tables: **page_tables,
            token_page_table_offsets: **pt_offsets,
            token_positions: **positions,
            selected_key_block_counts: **sel_counts,
            selected_key_block_indices: **sel_indices,
            split_k_scratch: **split_k,
            query_head_count: query_heads,
            kv_head_count: kv_heads,
            head_dim,
            compress_ratio: four,
            key_block_budget: four,
            tokens_per_page: sixteen,
            kv_page_stride_elements: page_stride_nz,
            page_count: NonZeroU32::MIN,
            token_count: sixteen,
            attention_output: **paged_out,
            kv_position_offset: 0,
        }),
        Qwen4SparseAttentionLaunch::PrepareQkvAndWriteKvRing(PrepareQkvAndWriteKvRing {
            query_gate_rows: **q_gate,
            raw_keys: **raw_k,
            raw_values: **raw_v,
            query_norm_weight: **q_norm,
            key_norm_weight: **k_norm,
            rotary_inv_freq: **inv_freq,
            token_slots: **slots,
            token_positions: **positions,
            epsilon: 1e-6_f64,
            query_head_count: query_heads,
            kv_head_count: kv_heads,
            head_dim,
            rotary_dim,
            slot_count: NonZeroU32::MIN,
            ring_capacity: twenty,
            token_count: sixteen,
            prepared_queries: **prep_q,
            attention_gate_rows: **gate,
            key_ring: **key_ring,
            value_ring: **val_ring,
            kv_position_offset: 0,
        }),
        Qwen4SparseAttentionLaunch::AttendKvRingAndGate(AttendKvRingAndGate {
            prepared_queries: **prep_q,
            attention_gate_rows: **gate,
            key_ring: **key_ring,
            value_ring: **val_ring,
            token_slots: **slots,
            token_positions: **positions,
            slot_min_valid_kv_positions: **start_zero,
            query_head_count: query_heads,
            kv_head_count: kv_heads,
            head_dim,
            slot_count: NonZeroU32::MIN,
            ring_capacity: twenty,
            effective_window: sixteen,
            token_count: sixteen,
            attention_output: **ring_out_before_spec,
            kv_position_offset: 0,
        }),
    ];
    for launch in launches {
        kernels.launch_on_stream(device, stream, &launch, DependentLaunch::AtCompletion)?;
    }
    Ok(())
}

fn slice_prep_ring(
    base: PrepareQkvAndWriteKvRing,
    RingCaseBuffers {
        q_row_bytes,
        kv_row_bytes,
        q_gate,
        raw_k,
        raw_v,
        slots,
        positions,
        prep_q,
        gate,
        ..
    }: &RingCaseBuffers,
    first_token: usize,
    count: NonZeroU32,
) -> Result<PrepareQkvAndWriteKvRing, Box<dyn Error>> {
    let count_usize = count.get() as usize;
    let q_gate_row = q_row_bytes.saturating_mul(2);
    let u32_bytes = size_of::<u32>();
    Ok(PrepareQkvAndWriteKvRing {
        query_gate_rows: q_gate.sub_region(
            first_token.saturating_mul(q_gate_row),
            count_usize.saturating_mul(q_gate_row),
        )?,
        raw_keys: raw_k.sub_region(
            first_token.saturating_mul(*kv_row_bytes),
            count_usize.saturating_mul(*kv_row_bytes),
        )?,
        raw_values: raw_v.sub_region(
            first_token.saturating_mul(*kv_row_bytes),
            count_usize.saturating_mul(*kv_row_bytes),
        )?,
        token_slots: slots.sub_region(
            first_token.saturating_mul(u32_bytes),
            count_usize.saturating_mul(u32_bytes),
        )?,
        token_positions: positions.sub_region(
            first_token.saturating_mul(u32_bytes),
            count_usize.saturating_mul(u32_bytes),
        )?,
        token_count: count,
        prepared_queries: prep_q.sub_region(
            first_token.saturating_mul(*q_row_bytes),
            count_usize.saturating_mul(*q_row_bytes),
        )?,
        attention_gate_rows: gate.sub_region(
            first_token.saturating_mul(*q_row_bytes),
            count_usize.saturating_mul(*q_row_bytes),
        )?,
        ..base
    })
}

fn enqueue_speculative_and_wraparound_ring(
    device: &CudaDevice,
    stream: &CudaStream,
    kernels: &Qwen4SparseAttentionKernels,
    RingCaseGeometry {
        query_heads,
        kv_heads,
        head_dim,
        rotary_dim,
        ..
    }: RingCaseGeometry,
    bufs: &RingCaseBuffers,
) -> Result<(), Box<dyn Error>> {
    let sixteen = NonZeroU32::new(EFFECTIVE_WINDOW).ok_or("nz")?;
    let twenty = NonZeroU32::new(RING_CAPACITY).ok_or("nz")?;
    let twenty_four = NonZeroU32::new(24).ok_or("nz")?;
    let four = NonZeroU32::new(4).ok_or("nz")?;
    let u32_bytes = size_of::<u32>();

    let base_prep = PrepareQkvAndWriteKvRing {
        query_gate_rows: *bufs.q_gate,
        raw_keys: *bufs.raw_k,
        raw_values: *bufs.raw_v,
        query_norm_weight: *bufs.q_norm,
        key_norm_weight: *bufs.k_norm,
        rotary_inv_freq: *bufs.inv_freq,
        token_slots: *bufs.slots,
        token_positions: *bufs.positions,
        epsilon: 1e-6_f64,
        query_head_count: query_heads,
        kv_head_count: kv_heads,
        head_dim,
        rotary_dim,
        slot_count: NonZeroU32::MIN,
        ring_capacity: twenty,
        token_count: twenty_four,
        prepared_queries: *bufs.prep_q,
        attention_gate_rows: *bufs.gate,
        key_ring: *bufs.key_ring,
        value_ring: *bufs.val_ring,
        kv_position_offset: 0,
    };
    let pos23_attend = AttendKvRingAndGate {
        prepared_queries: bufs
            .prep_q
            .sub_region(23_usize.saturating_mul(bufs.q_row_bytes), bufs.q_row_bytes)?,
        attention_gate_rows: bufs
            .gate
            .sub_region(23_usize.saturating_mul(bufs.q_row_bytes), bufs.q_row_bytes)?,
        key_ring: *bufs.key_ring,
        value_ring: *bufs.val_ring,
        token_slots: bufs
            .slots
            .sub_region(23_usize.saturating_mul(u32_bytes), u32_bytes)?,
        token_positions: bufs
            .positions
            .sub_region(23_usize.saturating_mul(u32_bytes), u32_bytes)?,
        slot_min_valid_kv_positions: *bufs.start_zero,
        query_head_count: query_heads,
        kv_head_count: kv_heads,
        head_dim,
        slot_count: NonZeroU32::MIN,
        ring_capacity: twenty,
        effective_window: sixteen,
        token_count: NonZeroU32::MIN,
        attention_output: bufs.ring_out_wrapped.sub_region(0, bufs.q_row_bytes)?,
        kv_position_offset: 0,
    };

    let launches = [
        Qwen4SparseAttentionLaunch::PrepareQkvAndWriteKvRing(slice_prep_ring(
            base_prep, bufs, 16, four,
        )?),
        Qwen4SparseAttentionLaunch::AttendKvRingAndGate(AttendKvRingAndGate {
            prepared_queries: *bufs.prep_q,
            attention_gate_rows: *bufs.gate,
            token_slots: *bufs.slots,
            token_positions: *bufs.positions,
            token_count: sixteen,
            attention_output: *bufs.ring_out_after_spec,
            ..pos23_attend
        }),
        Qwen4SparseAttentionLaunch::PrepareQkvAndWriteKvRing(slice_prep_ring(
            base_prep, bufs, 20, four,
        )?),
        Qwen4SparseAttentionLaunch::AttendKvRingAndGate(pos23_attend),
        Qwen4SparseAttentionLaunch::AttendKvRingAndGate(AttendKvRingAndGate {
            slot_min_valid_kv_positions: *bufs.start_16,
            attention_output: bufs.ring_out_restored.sub_region(0, bufs.q_row_bytes)?,
            ..pos23_attend
        }),
        Qwen4SparseAttentionLaunch::PrepareQkvAndWriteKvRing(PrepareQkvAndWriteKvRing {
            key_ring: *bufs.fresh_key_ring,
            value_ring: *bufs.fresh_val_ring,
            ..slice_prep_ring(base_prep, bufs, 8, sixteen)?
        }),
        Qwen4SparseAttentionLaunch::AttendKvRingAndGate(AttendKvRingAndGate {
            key_ring: *bufs.fresh_key_ring,
            value_ring: *bufs.fresh_val_ring,
            attention_output: bufs.fresh_out.sub_region(0, bufs.q_row_bytes)?,
            ..pos23_attend
        }),
    ];
    for launch in launches {
        kernels.launch_on_stream(device, stream, &launch, DependentLaunch::AtCompletion)?;
    }
    Ok(())
}

fn collect_and_free_ring_case(
    device: &CudaDevice,
    RingCaseBuffers {
        q_row_bytes,
        paged_out,
        ring_out_before_spec,
        ring_out_after_spec,
        ring_out_wrapped,
        ring_out_restored,
        fresh_out,
        start_16,
        start_zero,
        sel_indices,
        sel_counts,
        page_tables,
        pt_offsets,
        slots,
        positions,
        split_k,
        fresh_val_ring,
        fresh_key_ring,
        val_pages,
        key_pages,
        val_ring,
        key_ring,
        gate,
        prep_q,
        inv_freq,
        k_norm,
        q_norm,
        raw_v,
        raw_k,
        q_gate,
        ..
    }: RingCaseBuffers,
) -> Result<RingCaseOutputs, Box<dyn Error>> {
    let first16_bytes = 16_usize.saturating_mul(q_row_bytes);
    let paged_16 = download_bytes(device, &paged_out)?
        .get(..first16_bytes)
        .ok_or("paged slice")?
        .to_vec();
    let ring_before_16 = download_bytes(device, &ring_out_before_spec)?
        .get(..first16_bytes)
        .ok_or("ring before slice")?
        .to_vec();
    let ring_after_16 = download_bytes(device, &ring_out_after_spec)?
        .get(..first16_bytes)
        .ok_or("ring after slice")?
        .to_vec();
    let wrapped_pos23 = download_bytes(device, &ring_out_wrapped)?
        .get(..q_row_bytes)
        .ok_or("wrapped slice")?
        .to_vec();
    let fresh_pos23 = download_bytes(device, &fresh_out)?
        .get(..q_row_bytes)
        .ok_or("fresh slice")?
        .to_vec();
    let restored_pos23 = download_bytes(device, &ring_out_restored)?
        .get(..q_row_bytes)
        .ok_or("restored slice")?
        .to_vec();

    for alloc in [
        start_16,
        start_zero,
        sel_indices,
        sel_counts,
        page_tables,
        pt_offsets,
        slots,
        positions,
        split_k,
        fresh_out,
        fresh_val_ring,
        fresh_key_ring,
        ring_out_restored,
        ring_out_wrapped,
        ring_out_after_spec,
        ring_out_before_spec,
        paged_out,
        val_pages,
        key_pages,
        val_ring,
        key_ring,
        gate,
        prep_q,
        inv_freq,
        k_norm,
        q_norm,
        raw_v,
        raw_k,
        q_gate,
    ] {
        device.free_memory(alloc)?;
    }

    Ok(RingCaseOutputs {
        paged_16,
        ring_before_16,
        ring_after_16,
        wrapped_pos23,
        fresh_pos23,
        restored_pos23,
    })
}

#[derive(Clone, Copy)]
struct RingCaseGeometry {
    query_heads: NonZeroU32,
    kv_heads: NonZeroU32,
    head_dim: NonZeroU32,
    rotary_dim: NonZeroU32,
    seed: u64,
}

struct RingCaseBuffers {
    q_row_bytes: usize,
    kv_row_bytes: usize,
    page_stride: usize,
    q_gate: CudaDeviceAllocation,
    raw_k: CudaDeviceAllocation,
    raw_v: CudaDeviceAllocation,
    q_norm: CudaDeviceAllocation,
    k_norm: CudaDeviceAllocation,
    inv_freq: CudaDeviceAllocation,
    prep_q: CudaDeviceAllocation,
    gate: CudaDeviceAllocation,
    key_ring: CudaDeviceAllocation,
    val_ring: CudaDeviceAllocation,
    key_pages: CudaDeviceAllocation,
    val_pages: CudaDeviceAllocation,
    paged_out: CudaDeviceAllocation,
    ring_out_before_spec: CudaDeviceAllocation,
    ring_out_after_spec: CudaDeviceAllocation,
    ring_out_wrapped: CudaDeviceAllocation,
    ring_out_restored: CudaDeviceAllocation,
    fresh_key_ring: CudaDeviceAllocation,
    fresh_val_ring: CudaDeviceAllocation,
    fresh_out: CudaDeviceAllocation,
    split_k: CudaDeviceAllocation,
    positions: CudaDeviceAllocation,
    slots: CudaDeviceAllocation,
    pt_offsets: CudaDeviceAllocation,
    page_tables: CudaDeviceAllocation,
    sel_counts: CudaDeviceAllocation,
    sel_indices: CudaDeviceAllocation,
    start_zero: CudaDeviceAllocation,
    start_16: CudaDeviceAllocation,
}

struct RingCaseOutputs {
    paged_16: Vec<u8>,
    ring_before_16: Vec<u8>,
    ring_after_16: Vec<u8>,
    wrapped_pos23: Vec<u8>,
    fresh_pos23: Vec<u8>,
    restored_pos23: Vec<u8>,
}

#[test]
fn qwen4_qsa_kv_ring_matches_paged_attention_and_handles_speculative_wraparound() {
    let device = CudaDevice::open_only_visible().unwrap();
    let stream = CudaStream::new(&device).unwrap();
    let kernels = Qwen4SparseAttentionKernels::load(&device).unwrap();

    for geometry in [
        RingCaseGeometry {
            query_heads: NonZeroU32::new(16).unwrap(),
            kv_heads: NonZeroU32::new(2).unwrap(),
            head_dim: NonZeroU32::new(256).unwrap(),
            rotary_dim: NonZeroU32::new(64).unwrap(),
            seed: 0xA11CE_u64,
        },
        RingCaseGeometry {
            query_heads: NonZeroU32::new(4).unwrap(),
            kv_heads: NonZeroU32::new(2).unwrap(),
            head_dim: NonZeroU32::new(64).unwrap(),
            rotary_dim: NonZeroU32::new(32).unwrap(),
            seed: 0xB0B_u64,
        },
    ] {
        let bufs = allocate_ring_case_buffers(&device, geometry).unwrap();
        enqueue_paged_and_initial_ring(&device, &stream, &kernels, geometry, &bufs).unwrap();
        enqueue_speculative_and_wraparound_ring(&device, &stream, &kernels, geometry, &bufs)
            .unwrap();
        stream.synchronize(&device).unwrap();
        let outputs = collect_and_free_ring_case(&device, bufs).unwrap();

        let paged_f32 = bf16_to_f32_vec(&outputs.paged_16);
        let ring_f32 = bf16_to_f32_vec(&outputs.ring_before_16);
        assert_eq!(paged_f32.len(), ring_f32.len());
        let max_diff = paged_f32
            .iter()
            .zip(&ring_f32)
            .map(|(lhs, rhs)| (lhs - rhs).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_diff <= 1e-2_f32, "paged vs ring max diff {max_diff}");
        assert_eq!(outputs.ring_before_16, outputs.ring_after_16);
        assert_eq!(outputs.wrapped_pos23, outputs.fresh_pos23);
        assert_ne!(outputs.restored_pos23, outputs.wrapped_pos23);
    }

    stream.destroy(&device).unwrap();
    kernels.unload(&device).unwrap();
    device.close().unwrap();
    CudaDevice::verify_only_visible_released().unwrap();
}
