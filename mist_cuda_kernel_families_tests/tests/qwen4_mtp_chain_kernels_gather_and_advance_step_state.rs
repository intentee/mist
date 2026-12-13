use std::error::Error;
use std::fmt::Debug;
use std::num::NonZeroU32;

use mist_cuda_dependent_launch::dependent_launch::DependentLaunch;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_device_allocation::CudaDeviceAllocation;
use mist_cuda_driver_api::cuda_stream::CudaStream;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_qwen4_mtp_chain_kernels::advance_mtp_chain_step::AdvanceMtpChainStep;
use mist_cuda_qwen4_mtp_chain_kernels::gather_slot_hyper_states::GatherSlotHyperStates;

fn upload_u32s(
    mem: KernelCaseDeviceMemory<'_>,
    words: &[u32],
) -> Result<CudaDeviceAllocation, Box<dyn Error>> {
    let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    Ok(mem.uploaded(&bytes)?)
}

fn ensure_eq<TValue: Debug + PartialEq>(
    actual: &TValue,
    expected: &TValue,
    label: &str,
) -> Result<(), Box<dyn Error>> {
    if actual == expected {
        Ok(())
    } else {
        Err(format!("{label}: expected {expected:?}, got {actual:?}").into())
    }
}

fn download_u32s(
    device: &CudaDevice,
    alloc: &CudaDeviceAllocation,
) -> Result<Vec<u32>, Box<dyn Error>> {
    let bytes = KernelCaseDeviceMemory { device }.downloaded_bytes(alloc)?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&chunk| u32::from_le_bytes(chunk))
        .collect())
}

fn allocate_mtp_chain_buffers(
    device: &CudaDevice,
) -> Result<MtpChainKernelBuffers, Box<dyn Error>> {
    let mem = KernelCaseDeviceMemory { device };
    let slot_hyper: Vec<u32> = (0_u32..64)
        .map(|idx| 0x1000_u32.saturating_add(idx))
        .collect();
    let input_hyper: Vec<u32> = (0_u32..24)
        .map(|idx| 0x2000_u32.saturating_add(idx))
        .collect();
    let committed_tail: Vec<u32> = (0_u32..12)
        .map(|idx| 0x3000_u32.saturating_add(idx))
        .collect();
    let sampled = vec![
        0_u32,
        42,
        0x3F80_0000,
        0,
        0_u32,
        77,
        0x4000_0000,
        0,
        1_u32,
        99,
        0,
        0,
        0_u32,
        11,
        0x3F80_0000,
        0,
    ];
    let chain_records = mem.allocated(192)?;
    let output_hyper = mem.allocated(96)?;
    let scratch_tail = mem.allocated(48)?;
    device.zero_memory(&chain_records)?;
    device.zero_memory(&output_hyper)?;
    device.zero_memory(&scratch_tail)?;

    Ok(MtpChainKernelBuffers {
        slot_hyper_states: upload_u32s(mem, &slot_hyper)?,
        input_hyper_states: upload_u32s(mem, &input_hyper)?,
        output_hyper_states: output_hyper,
        committed_qsa_tail: upload_u32s(mem, &committed_tail)?,
        scratch_qsa_tail: scratch_tail,
        sampled_records: upload_u32s(mem, &sampled)?,
        chain_sampled_records: chain_records,
        sequence_slots: upload_u32s(mem, &[1, 0, 2, 3])?,
        sequence_page_table_offsets: upload_u32s(mem, &[10, 20, 30, 40])?,
        sequence_token_starts: upload_u32s(mem, &[0, 2, 3, 5])?,
        sequence_token_counts: upload_u32s(mem, &[2, 1, 2, 1])?,
        sequence_past_lengths: upload_u32s(mem, &[5, 8, 12, 0])?,
        token_ids: upload_u32s(mem, &[0; 4])?,
        token_positions: upload_u32s(mem, &[0; 4])?,
        token_page_table_offsets: upload_u32s(mem, &[0; 4])?,
        readout_row_indices: upload_u32s(mem, &[0; 4])?,
        single_use_token_ids: upload_u32s(mem, &[42, 99, u32::MAX, u32::MAX])?,
        sampling_row_configs: upload_u32s(mem, &[0; 48])?,
    })
}

fn verify_gathered_hyper_states(
    device: &CudaDevice,
    output_hyper_states: &CudaDeviceAllocation,
) -> Result<(), Box<dyn Error>> {
    let gathered = download_u32s(device, output_hyper_states)?;
    ensure_eq(
        &gathered.get(0..4),
        &Some(&[0x1010, 0x1011, 0x1012, 0x1013][..]),
        "seq0 r0",
    )?;
    ensure_eq(
        &gathered.get(4..8),
        &Some(&[0x1014, 0x1015, 0x1016, 0x1017][..]),
        "seq0 r1",
    )?;
    ensure_eq(
        &gathered.get(8..12),
        &Some(&[0x1000, 0x1001, 0x1002, 0x1003][..]),
        "seq1 r0",
    )?;
    ensure_eq(
        &gathered.get(12..16),
        &Some(&[0x1020, 0x1021, 0x1022, 0x1023][..]),
        "seq2 r0",
    )?;
    ensure_eq(
        &gathered.get(16..20),
        &Some(&[0x1024, 0x1025, 0x1026, 0x1027][..]),
        "seq2 r1",
    )?;
    ensure_eq(
        &gathered.get(20..24),
        &Some(&[0, 0, 0, 0][..]),
        "dummy zeroed",
    )
}

fn verify_advanced_mtp_chain_state(
    device: &CudaDevice,
    MtpChainKernelBuffers {
        output_hyper_states,
        scratch_qsa_tail,
        chain_sampled_records,
        sequence_token_starts,
        sequence_token_counts,
        sequence_past_lengths,
        token_ids,
        token_positions,
        token_page_table_offsets,
        readout_row_indices,
        sampling_row_configs,
        ..
    }: &MtpChainKernelBuffers,
) -> Result<(), Box<dyn Error>> {
    ensure_eq(
        &download_u32s(device, token_ids)?,
        &vec![42, 77, 0, 0],
        "token_ids",
    )?;
    ensure_eq(
        &download_u32s(device, token_positions)?,
        &vec![7, 9, 14, 0],
        "token_positions",
    )?;
    ensure_eq(
        &download_u32s(device, sequence_past_lengths)?,
        &vec![7, 9, 14, 0],
        "past_lengths",
    )?;
    ensure_eq(
        &download_u32s(device, token_page_table_offsets)?,
        &vec![10, 20, 30, 40],
        "token_pt_offsets",
    )?;
    ensure_eq(
        &download_u32s(device, sequence_token_starts)?,
        &vec![0, 1, 2, 3],
        "seq_starts",
    )?;
    ensure_eq(
        &download_u32s(device, sequence_token_counts)?,
        &vec![1, 1, 1, 1],
        "seq_counts",
    )?;
    ensure_eq(
        &download_u32s(device, readout_row_indices)?,
        &vec![0, 1, 2, 3],
        "readout_rows",
    )?;

    let out_hyper = download_u32s(device, output_hyper_states)?;
    ensure_eq(
        &out_hyper.get(0..4),
        &Some(&[0x2004, 0x2005, 0x2006, 0x2007][..]),
        "out0",
    )?;
    ensure_eq(
        &out_hyper.get(4..8),
        &Some(&[0x2008, 0x2009, 0x200A, 0x200B][..]),
        "out1",
    )?;
    ensure_eq(
        &out_hyper.get(8..12),
        &Some(&[0x2010, 0x2011, 0x2012, 0x2013][..]),
        "out2",
    )?;
    ensure_eq(
        &out_hyper.get(12..16),
        &Some(&[0, 0, 0, 0][..]),
        "out_dummy",
    )?;

    let scratch_tail = download_u32s(device, scratch_qsa_tail)?;
    ensure_eq(
        &scratch_tail.get(0..9),
        &Some(
            &[
                0x3000, 0x3001, 0x3002, 0x3003, 0x3004, 0x3005, 0x3006, 0x3007, 0x3008,
            ][..],
        ),
        "scratch_tail",
    )?;
    ensure_eq(
        &scratch_tail.get(9..12),
        &Some(&[0, 0, 0][..]),
        "dummy_tail",
    )?;

    let cfgs = download_u32s(device, sampling_row_configs)?;
    ensure_eq(
        &cfgs.get(8).copied(),
        &Some(1_u32 << 3),
        "seq0 exclude flag",
    )?;
    ensure_eq(&cfgs.get(11).copied(), &Some(42), "seq0 excluded token")?;
    ensure_eq(&cfgs.get(20).copied(), &Some(0), "seq1 unchanged flags")?;

    let chain_recs = download_u32s(device, chain_sampled_records)?;
    ensure_eq(
        &chain_recs.get(0..4),
        &Some(&[0, 42, 0x3F80_0000, 0][..]),
        "step0 seq0",
    )?;
    ensure_eq(
        &chain_recs.get(12..16),
        &Some(&[0, 0, 0, 0][..]),
        "step0 dummy",
    )?;
    ensure_eq(
        &chain_recs.get(16..20),
        &Some(&[0, 42, 0x3F80_0000, 0][..]),
        "step1 seq0",
    )
}

fn free_mtp_chain_buffers(
    device: &CudaDevice,
    MtpChainKernelBuffers {
        slot_hyper_states,
        input_hyper_states,
        output_hyper_states,
        committed_qsa_tail,
        scratch_qsa_tail,
        sampled_records,
        chain_sampled_records,
        sequence_slots,
        sequence_page_table_offsets,
        sequence_token_starts,
        sequence_token_counts,
        sequence_past_lengths,
        token_ids,
        token_positions,
        token_page_table_offsets,
        readout_row_indices,
        single_use_token_ids,
        sampling_row_configs,
    }: MtpChainKernelBuffers,
) -> Result<(), Box<dyn Error>> {
    for alloc in [
        sampling_row_configs,
        single_use_token_ids,
        readout_row_indices,
        token_page_table_offsets,
        token_positions,
        token_ids,
        sequence_past_lengths,
        sequence_token_counts,
        sequence_token_starts,
        sequence_page_table_offsets,
        sequence_slots,
        chain_sampled_records,
        sampled_records,
        scratch_qsa_tail,
        committed_qsa_tail,
        output_hyper_states,
        input_hyper_states,
        slot_hyper_states,
    ] {
        device.free_memory(alloc)?;
    }
    Ok(())
}

struct MtpChainKernelBuffers {
    slot_hyper_states: CudaDeviceAllocation,
    input_hyper_states: CudaDeviceAllocation,
    output_hyper_states: CudaDeviceAllocation,
    committed_qsa_tail: CudaDeviceAllocation,
    scratch_qsa_tail: CudaDeviceAllocation,
    sampled_records: CudaDeviceAllocation,
    chain_sampled_records: CudaDeviceAllocation,
    sequence_slots: CudaDeviceAllocation,
    sequence_page_table_offsets: CudaDeviceAllocation,
    sequence_token_starts: CudaDeviceAllocation,
    sequence_token_counts: CudaDeviceAllocation,
    sequence_past_lengths: CudaDeviceAllocation,
    token_ids: CudaDeviceAllocation,
    token_positions: CudaDeviceAllocation,
    token_page_table_offsets: CudaDeviceAllocation,
    readout_row_indices: CudaDeviceAllocation,
    single_use_token_ids: CudaDeviceAllocation,
    sampling_row_configs: CudaDeviceAllocation,
}

#[test]
fn qwen4_mtp_chain_kernels_gather_slot_states_and_advance_chain_steps() -> Result<(), Box<dyn Error>>
{
    let kernels = KernelFamilies::load(CudaDevice::open_only_visible()?)?;
    let device = kernels.device();
    let stream = CudaStream::new(device)?;
    let bufs = allocate_mtp_chain_buffers(device)?;

    let four = NonZeroU32::new(4).ok_or("non-zero")?;
    let six = NonZeroU32::new(6).ok_or("non-zero")?;
    let three = NonZeroU32::new(3).ok_or("non-zero")?;
    let vocab = NonZeroU32::new(100).ok_or("non-zero")?;

    kernels
        .qwen4_mtp_chain()
        .enqueue_gather_slot_hyper_states_on_stream(
            device,
            &stream,
            &GatherSlotHyperStates {
                slot_hyper_states: *bufs.slot_hyper_states,
                sequence_slots: *bufs.sequence_slots,
                sequence_token_starts: *bufs.sequence_token_starts,
                sequence_token_counts: *bufs.sequence_token_counts,
                output_hyper_states: *bufs.output_hyper_states,
                sequence_count: four,
                slot_count: four,
                dummy_slot: 3,
                slot_stride_rows: four,
                hyper_row_u32_words: four,
                output_hyper_row_count: six,
            },
            DependentLaunch::AtCompletion,
        )?;
    stream.synchronize(device)?;
    verify_gathered_hyper_states(device, &bufs.output_hyper_states)?;

    let base_advance = AdvanceMtpChainStep {
        sampled_logit_records: *bufs.sampled_records,
        chain_sampled_records: *bufs.chain_sampled_records,
        input_hyper_states: *bufs.input_hyper_states,
        output_hyper_states: *bufs.output_hyper_states,
        committed_qsa_tail: *bufs.committed_qsa_tail,
        scratch_qsa_tail: *bufs.scratch_qsa_tail,
        sequence_slots: *bufs.sequence_slots,
        sequence_page_table_offsets: *bufs.sequence_page_table_offsets,
        sequence_token_starts: *bufs.sequence_token_starts,
        sequence_token_counts: *bufs.sequence_token_counts,
        sequence_past_lengths: *bufs.sequence_past_lengths,
        token_ids: *bufs.token_ids,
        token_positions: *bufs.token_positions,
        token_page_table_offsets: *bufs.token_page_table_offsets,
        readout_row_indices: *bufs.readout_row_indices,
        single_use_token_ids: *bufs.single_use_token_ids,
        sampling_row_configs: *bufs.sampling_row_configs,
        bucket_sequence_count: four,
        slot_count: four,
        dummy_slot: 3,
        vocabulary_size: vocab,
        hyper_row_u32_words: four,
        input_hyper_row_count: six,
        qsa_tail_slot_u32_words: three,
        step_index: 0,
        advance_for_next_step: true,
        copy_qsa_tail_from_committed: true,
    };

    kernels
        .qwen4_mtp_chain()
        .enqueue_advance_mtp_chain_step_on_stream(
            device,
            &stream,
            &base_advance,
            DependentLaunch::AtCompletion,
        )?;
    kernels
        .qwen4_mtp_chain()
        .enqueue_advance_mtp_chain_step_on_stream(
            device,
            &stream,
            &AdvanceMtpChainStep {
                step_index: 1,
                advance_for_next_step: false,
                copy_qsa_tail_from_committed: false,
                ..base_advance
            },
            DependentLaunch::AtCompletion,
        )?;
    stream.synchronize(device)?;

    verify_advanced_mtp_chain_state(device, &bufs)?;
    free_mtp_chain_buffers(device, bufs)?;
    stream.destroy(device)?;
    kernels.unload()?.close()?;
    CudaDevice::verify_only_visible_released()?;
    Ok(())
}
