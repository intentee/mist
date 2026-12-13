use std::error::Error;
use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_device_allocation::CudaDeviceAllocation;
use mist_cuda_driver_api::cuda_stream::CudaStream;
use mist_cuda_gated_delta_rule_kernels::causal_convolve_channels::CausalConvolveChannels;
use mist_cuda_gated_delta_rule_kernels::commit_convolution_history::CommitConvolutionHistory;
use mist_cuda_gated_delta_rule_kernels::convolution_states::ConvolutionStates;
use mist_cuda_gated_delta_rule_kernels::convolve_channels_and_derive_token_gates::ConvolveChannelsAndDeriveTokenGates;
use mist_cuda_gated_delta_rule_kernels::delta_rule_decay_parameters::DeltaRuleDecayParameters;
use mist_cuda_gated_delta_rule_kernels::delta_rule_token_gate_inputs::DeltaRuleTokenGateInputs;
use mist_cuda_gated_delta_rule_kernels::derive_delta_rule_token_gates::DeriveDeltaRuleTokenGates;
use mist_cuda_gated_delta_rule_kernels::gated_delta_rule_kernels_error::GatedDeltaRuleKernelsError;
use mist_cuda_gated_delta_rule_kernels::mid_segment_snapshot_saves::MidSegmentSnapshotSaves;
use mist_cuda_gated_delta_rule_kernels::recurrent_state_fragments::RecurrentStateFragments;
use mist_cuda_gated_delta_rule_kernels::segment_chunks::SegmentChunks;
use mist_cuda_gated_delta_rule_kernels::slotted_sequences::SlottedSequences;
use mist_cuda_kernel_buffer_argument_checks::token_row_columns::TokenRowColumns;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_segment_chunk::segment_chunk::SegmentChunk;

fn allocate_gdn_commit_buffers(
    device: &CudaDevice,
) -> Result<GdnConvCommitTestBuffers, Box<dyn Error>> {
    let mem = KernelCaseDeviceMemory { device };
    let inputs: Vec<f32> = (0_u16..256)
        .map(|index| (f32::from(index.checked_rem(19).unwrap_or(0)) - 9.0_f32) * 0.125_f32)
        .collect();
    let weights: Vec<u8> = (0_u16..128)
        .map(|index| (f32::from(index.checked_rem(7).unwrap_or(0)) - 3.0_f32) * 0.25_f32)
        .flat_map(f32::to_le_bytes)
        .collect();
    let zeros = mem.allocated(256)?;
    device.zero_memory(&zeros)?;
    let token_gates_out = mem.allocated(256)?;
    device.zero_memory(&token_gates_out)?;
    let imm_frag0 = mem.allocated(384)?;
    let imm_frag1 = mem.allocated(384)?;
    let def_frag0 = mem.allocated(384)?;
    let def_frag1 = mem.allocated(384)?;
    for state in [&imm_frag0, &imm_frag1, &def_frag0, &def_frag1] {
        device.zero_memory(state)?;
    }
    let ptr_bytes = |first: &CudaDeviceAllocation, second: &CudaDeviceAllocation| -> Vec<u8> {
        [first.device_pointer, second.device_pointer]
            .into_iter()
            .flat_map(u64::to_le_bytes)
            .collect()
    };
    let chunk = SegmentChunk {
        sequence: 0,
        chunk_of_segment: 0,
    };
    let chunk_bytes = [
        chunk.sequence.to_le_bytes(),
        chunk.chunk_of_segment.to_le_bytes(),
    ]
    .concat();
    let layer_frag_bytes: Vec<u8> = [0_u32, 1].into_iter().flat_map(u32::to_le_bytes).collect();
    Ok(GdnConvCommitTestBuffers {
        inputs: mem.uploaded(&Bf16Dtype.encode_from_f32(&inputs))?,
        weights: mem.uploaded(&weights)?,
        out_imm: mem.allocated(256)?,
        out_def: mem.allocated(256)?,
        zeros,
        token_gates_out,
        imm_ptrs: mem.uploaded(&ptr_bytes(&imm_frag0, &imm_frag1))?,
        def_ptrs: mem.uploaded(&ptr_bytes(&def_frag0, &def_frag1))?,
        imm_frag0,
        imm_frag1,
        def_frag0,
        def_frag1,
        layer_frags: mem.uploaded(&layer_frag_bytes)?,
        starts: mem.uploaded(&0_u32.to_le_bytes())?,
        counts_all: mem.uploaded(&4_u32.to_le_bytes())?,
        counts_acc: mem.uploaded(&2_u32.to_le_bytes())?,
        slots: mem.uploaded(&0_u32.to_le_bytes())?,
        chunks: mem.uploaded(&chunk_bytes)?,
    })
}

fn free_gdn_commit_buffers(
    device: &CudaDevice,
    GdnConvCommitTestBuffers {
        inputs,
        weights,
        out_imm,
        out_def,
        zeros,
        token_gates_out,
        imm_frag0,
        imm_frag1,
        def_frag0,
        def_frag1,
        imm_ptrs,
        def_ptrs,
        layer_frags,
        starts,
        counts_all,
        counts_acc,
        slots,
        chunks,
    }: GdnConvCommitTestBuffers,
) -> Result<(), Box<dyn Error>> {
    for alloc in [
        chunks,
        slots,
        counts_acc,
        counts_all,
        starts,
        layer_frags,
        def_ptrs,
        imm_ptrs,
        def_frag1,
        def_frag0,
        imm_frag1,
        imm_frag0,
        token_gates_out,
        zeros,
        out_def,
        out_imm,
        weights,
        inputs,
    ] {
        device.free_memory(alloc)?;
    }
    Ok(())
}

fn zeroed_token_gates(
    GdnConvCommitTestBuffers {
        zeros,
        token_gates_out,
        ..
    }: &GdnConvCommitTestBuffers,
) -> DeriveDeltaRuleTokenGates {
    let cols = TokenRowColumns {
        rows: **zeros,
        row_column_count: NonZeroU32::MIN,
        first_column: 0,
    };
    DeriveDeltaRuleTokenGates {
        gate_inputs: DeltaRuleTokenGateInputs {
            decay_inputs: cols,
            beta_inputs: cols,
        },
        decay_parameters: DeltaRuleDecayParameters {
            decay_rates: **zeros,
            dt_biases: **zeros,
        },
        token_count: NonZeroU32::new(4).unwrap_or(NonZeroU32::MIN),
        value_head_count: NonZeroU32::MIN,
        token_gates: **token_gates_out,
    }
}

fn run_immediate_and_deferred_layers(
    kernels: &KernelFamilies,
    buffers: &GdnConvCommitTestBuffers,
) -> Result<(), Box<dyn Error>> {
    let device = kernels.device();
    let empty_snapshots = MidSegmentSnapshotSaves {
        sequence_snapshot_starts: *buffers.zeros,
        sequence_snapshot_counts: *buffers.zeros,
        snapshot_token_counts_in_segment: *buffers.zeros,
        fragment_addresses: *buffers.zeros,
        snapshot_capacity: NonZeroU32::MIN,
    };
    let token_gates = zeroed_token_gates(buffers);
    let four = NonZeroU32::new(4).unwrap_or(NonZeroU32::MIN);
    let two = NonZeroU32::new(2).unwrap_or(NonZeroU32::MIN);
    let thirty_two = NonZeroU32::new(32).unwrap_or(NonZeroU32::MIN);
    for layer in 0_u32..2 {
        let offset = usize::try_from(layer)?.saturating_mul(256);
        let layer_input = buffers.inputs.sub_region(offset, 256)?;
        let base_conv = CausalConvolveChannels {
            inputs: layer_input,
            channel_kernels: *buffers.weights,
            token_count: four,
            sequences: SlottedSequences {
                token_starts: *buffers.starts,
                token_counts: *buffers.counts_acc,
                sequence_slots: *buffers.slots,
                sequence_count: NonZeroU32::MIN,
            },
            token_chunks: SegmentChunks {
                chunks: *buffers.chunks,
                chunk_count: NonZeroU32::MIN,
            },
            states: ConvolutionStates {
                fragments: RecurrentStateFragments {
                    addresses: *buffers.imm_ptrs,
                    sequence_slot_count: NonZeroU32::MIN,
                    fragments_per_sequence_slot: two,
                    first_fragment: layer,
                },
                channel_count: thirty_two,
                kernel_size: four,
            },
            mid_segment_snapshot_saves: empty_snapshots,
            outputs: *buffers.out_imm,
            defer_state_update: false,
        };
        let deferred_conv = CausalConvolveChannels {
            sequences: SlottedSequences {
                token_counts: *buffers.counts_all,
                ..base_conv.sequences
            },
            states: ConvolutionStates {
                fragments: RecurrentStateFragments {
                    addresses: *buffers.def_ptrs,
                    ..base_conv.states.fragments
                },
                ..base_conv.states
            },
            outputs: *buffers.out_def,
            defer_state_update: true,
            ..base_conv
        };
        for convolution in [base_conv, deferred_conv] {
            kernels
                .gated_delta_rule()
                .convolve_channels_and_derive_token_gates(
                    device,
                    &ConvolveChannelsAndDeriveTokenGates {
                        convolution,
                        token_gates,
                    },
                )?;
        }
    }
    Ok(())
}

struct GdnConvCommitTestBuffers {
    inputs: CudaDeviceAllocation,
    weights: CudaDeviceAllocation,
    out_imm: CudaDeviceAllocation,
    out_def: CudaDeviceAllocation,
    zeros: CudaDeviceAllocation,
    token_gates_out: CudaDeviceAllocation,
    imm_frag0: CudaDeviceAllocation,
    imm_frag1: CudaDeviceAllocation,
    def_frag0: CudaDeviceAllocation,
    def_frag1: CudaDeviceAllocation,
    imm_ptrs: CudaDeviceAllocation,
    def_ptrs: CudaDeviceAllocation,
    layer_frags: CudaDeviceAllocation,
    starts: CudaDeviceAllocation,
    counts_all: CudaDeviceAllocation,
    counts_acc: CudaDeviceAllocation,
    slots: CudaDeviceAllocation,
    chunks: CudaDeviceAllocation,
}

#[test]
fn deferred_gdn_conv_commit_with_partial_accept_matches_immediate_and_validates_bounds() {
    let kernels = KernelFamilies::load(CudaDevice::open_only_visible().unwrap()).unwrap();
    let device = kernels.device();
    let stream = CudaStream::new(device).unwrap();
    let mem = KernelCaseDeviceMemory { device };
    let buffers = allocate_gdn_commit_buffers(device).unwrap();

    run_immediate_and_deferred_layers(&kernels, &buffers).unwrap();

    let valid_commit = CommitConvolutionHistory {
        saved_inputs: *buffers.inputs,
        sequences: SlottedSequences {
            token_starts: *buffers.starts,
            token_counts: *buffers.counts_acc,
            sequence_slots: *buffers.slots,
            sequence_count: NonZeroU32::MIN,
        },
        token_count: NonZeroU32::new(4).unwrap(),
        sequence_slot_count: NonZeroU32::MIN,
        channel_count: NonZeroU32::new(32).unwrap(),
        kernel_size: NonZeroU32::new(4).unwrap(),
        recurrent_state_fragment_addresses: *buffers.def_ptrs,
        fragments_per_sequence_slot: NonZeroU32::new(2).unwrap(),
        layer_conv_fragments: *buffers.layer_frags,
        layer_count: NonZeroU32::new(2).unwrap(),
        layer_input_stride_elements: 128,
    };

    kernels
        .gated_delta_rule()
        .enqueue_commit_convolution_history_on_stream(device, &stream, &valid_commit)
        .unwrap();
    stream.synchronize(device).unwrap();

    assert_eq!(
        mem.downloaded_bytes(&buffers.def_frag0).unwrap(),
        mem.downloaded_bytes(&buffers.imm_frag0).unwrap()
    );
    assert_eq!(
        mem.downloaded_bytes(&buffers.def_frag1).unwrap(),
        mem.downloaded_bytes(&buffers.imm_frag1).unwrap()
    );

    assert!(matches!(
        kernels
            .gated_delta_rule()
            .enqueue_commit_convolution_history_on_stream(
                device,
                &stream,
                &CommitConvolutionHistory {
                    kernel_size: NonZeroU32::new(16).unwrap(),
                    ..valid_commit
                },
            ),
        Err(GatedDeltaRuleKernelsError::CausalConvolveChannelsKernelLongerThanItsMaximum { .. })
    ));
    assert!(matches!(
        kernels
            .gated_delta_rule()
            .enqueue_commit_convolution_history_on_stream(
                device,
                &stream,
                &CommitConvolutionHistory {
                    layer_count: NonZeroU32::new(70_000).unwrap(),
                    ..valid_commit
                },
            ),
        Err(GatedDeltaRuleKernelsError::CausalConvolveChannelsChannelBlocksPastGridLimit { .. })
    ));

    free_gdn_commit_buffers(device, buffers).unwrap();
    stream.destroy(device).unwrap();
    kernels.unload().unwrap().close().unwrap();
    assert!(CudaDevice::verify_only_visible_released().is_ok());
}
