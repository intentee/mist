use std::error::Error;
use std::num::NonZeroU32;

use mist_cuda_dependent_launch::dependent_launch::DependentLaunch;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_device_allocation::CudaDeviceAllocation;
use mist_cuda_driver_api::cuda_stream::CudaStream;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_qwen4_ple_kernels::commit_ple_convolution_history::CommitPleConvolutionHistory;
use mist_cuda_qwen4_ple_kernels::dilated_conv1d_silu_add::DilatedConv1dSiluAdd;
use mist_cuda_qwen4_ple_kernels::qwen4_ple_launch::Qwen4PleLaunch;
use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;

fn allocate_ple_conv_buffers(device: &CudaDevice) -> Result<PleConvTestBuffers, Box<dyn Error>> {
    let mem = KernelCaseDeviceMemory { device };
    let series = |modulo: u16, bias: f32, scale: f32| -> Vec<f32> {
        (0_u16..48)
            .map(|index| (f32::from(index.checked_rem(modulo).unwrap_or(0)) - bias) * scale)
            .collect()
    };
    let hidden = series(9, 4.0, 0.1);
    let imm_states = mem.allocated(216)?;
    let def_states = mem.allocated(216)?;
    device.zero_memory(&imm_states)?;
    device.zero_memory(&def_states)?;
    Ok(PleConvTestBuffers {
        input: mem.uploaded(&Bf16Dtype.encode_from_f32(&series(11, 5.0, 0.2)))?,
        gated: mem.uploaded(&Bf16Dtype.encode_from_f32(&series(7, 3.0, 0.15)))?,
        weights: mem.uploaded(&Bf16Dtype.encode_from_f32(&series(5, 2.0, 0.25)))?,
        hidden_imm: mem.uploaded(&Bf16Dtype.encode_from_f32(&hidden))?,
        hidden_def: mem.uploaded(&Bf16Dtype.encode_from_f32(&hidden))?,
        imm_states,
        def_states,
        slots: mem.uploaded(&0_u32.to_le_bytes())?,
        starts: mem.uploaded(&0_u32.to_le_bytes())?,
        counts_all: mem.uploaded(&4_u32.to_le_bytes())?,
        counts_acc: mem.uploaded(&2_u32.to_le_bytes())?,
    })
}

fn free_ple_conv_buffers(
    device: &CudaDevice,
    PleConvTestBuffers {
        input,
        gated,
        weights,
        hidden_imm,
        hidden_def,
        imm_states,
        def_states,
        slots,
        starts,
        counts_all,
        counts_acc,
    }: PleConvTestBuffers,
) -> Result<(), Box<dyn Error>> {
    for alloc in [
        counts_acc, counts_all, starts, slots, def_states, imm_states, hidden_def, hidden_imm,
        weights, gated, input,
    ] {
        device.free_memory(alloc)?;
    }
    Ok(())
}

struct PleConvTestBuffers {
    input: CudaDeviceAllocation,
    gated: CudaDeviceAllocation,
    weights: CudaDeviceAllocation,
    hidden_imm: CudaDeviceAllocation,
    hidden_def: CudaDeviceAllocation,
    imm_states: CudaDeviceAllocation,
    def_states: CudaDeviceAllocation,
    slots: CudaDeviceAllocation,
    starts: CudaDeviceAllocation,
    counts_all: CudaDeviceAllocation,
    counts_acc: CudaDeviceAllocation,
}

#[test]
fn deferred_ple_conv_commit_with_partial_accept_matches_immediate_execution() {
    let kernels = KernelFamilies::load(CudaDevice::open_only_visible().unwrap()).unwrap();
    let device = kernels.device();
    let stream = CudaStream::new(device).unwrap();
    let mem = KernelCaseDeviceMemory { device };
    let buffers = allocate_ple_conv_buffers(device).unwrap();

    let base_conv = DilatedConv1dSiluAdd {
        conv_input: *buffers.input,
        gated_value: *buffers.gated,
        conv_weight: *buffers.weights,
        conv_states: *buffers.imm_states,
        sequence_slots: *buffers.slots,
        sequence_token_starts: *buffers.starts,
        sequence_token_counts: *buffers.counts_acc,
        channel_count: NonZeroU32::new(12).unwrap(),
        kernel_size: NonZeroU32::new(4).unwrap(),
        dilation: NonZeroU32::new(3).unwrap(),
        slot_count: NonZeroU32::MIN,
        sequence_count: NonZeroU32::MIN,
        total_token_count: NonZeroU32::new(4).unwrap(),
        residual_hidden_states: *buffers.hidden_imm,
        defer_state_update: false,
    };

    for launch in [
        Qwen4PleLaunch::DilatedConv1dSiluAdd(base_conv),
        Qwen4PleLaunch::DilatedConv1dSiluAdd(DilatedConv1dSiluAdd {
            conv_states: *buffers.def_states,
            sequence_token_counts: *buffers.counts_all,
            residual_hidden_states: *buffers.hidden_def,
            defer_state_update: true,
            ..base_conv
        }),
        Qwen4PleLaunch::CommitPleConvolutionHistory(CommitPleConvolutionHistory {
            conv_input: *buffers.input,
            conv_states: *buffers.def_states,
            sequence_slots: *buffers.slots,
            sequence_token_starts: *buffers.starts,
            accepted_token_counts: *buffers.counts_acc,
            channel_count: NonZeroU32::new(12).unwrap(),
            kernel_size: NonZeroU32::new(4).unwrap(),
            dilation: NonZeroU32::new(3).unwrap(),
            slot_count: NonZeroU32::MIN,
            sequence_count: NonZeroU32::MIN,
            total_token_count: NonZeroU32::new(4).unwrap(),
        }),
    ] {
        kernels
            .qwen4_ple()
            .launch_on_stream(device, &stream, &launch, DependentLaunch::AtCompletion)
            .unwrap();
    }
    stream.synchronize(device).unwrap();

    assert_eq!(
        mem.downloaded_bytes(&buffers.def_states).unwrap(),
        mem.downloaded_bytes(&buffers.imm_states).unwrap()
    );
    let imm_out = mem.downloaded(&buffers.hidden_imm, &Bf16Dtype).unwrap();
    let def_out = mem.downloaded(&buffers.hidden_def, &Bf16Dtype).unwrap();
    assert_eq!(def_out.get(..24).unwrap(), imm_out.get(..24).unwrap());

    free_ple_conv_buffers(device, buffers).unwrap();
    stream.destroy(device).unwrap();
    kernels.unload().unwrap().close().unwrap();
    assert!(CudaDevice::verify_only_visible_released().is_ok());
}
