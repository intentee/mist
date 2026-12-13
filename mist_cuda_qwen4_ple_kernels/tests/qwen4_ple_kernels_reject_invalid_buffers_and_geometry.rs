use std::num::NonZeroU32;

use mist_cuda_dependent_launch::dependent_launch::DependentLaunch;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_stream::CudaStream;
use mist_cuda_qwen4_ple_kernels::commit_ple_convolution_history::CommitPleConvolutionHistory;
use mist_cuda_qwen4_ple_kernels::dequantize_fp8_ngram_rows::DequantizeFp8NgramRows;
use mist_cuda_qwen4_ple_kernels::dilated_conv1d_silu_add::DilatedConv1dSiluAdd;
use mist_cuda_qwen4_ple_kernels::qwen4_ple_buffer_argument::Qwen4PleBufferArgument;
use mist_cuda_qwen4_ple_kernels::qwen4_ple_kernels::Qwen4PleKernels;
use mist_cuda_qwen4_ple_kernels::qwen4_ple_kernels_error::Qwen4PleKernelsError;
use mist_cuda_qwen4_ple_kernels::qwen4_ple_launch::Qwen4PleLaunch;
use mist_cuda_qwen4_ple_kernels::signed_sqrt_gate::SignedSqrtGate;

#[test]
fn qwen4_ple_kernels_reject_undersized_buffers_overflow_and_bad_conv_geometry() {
    let device = CudaDevice::open_only_visible().unwrap();
    let stream = CudaStream::new(&device).unwrap();
    let kernels = Qwen4PleKernels::load(&device).unwrap();
    let tiny = device.allocate_memory(2).unwrap();
    let big = device.allocate_memory(4096).unwrap();
    let four = NonZeroU32::new(4).unwrap();
    let eight = NonZeroU32::new(8).unwrap();
    let one = NonZeroU32::new(1).unwrap();

    for argument in [
        Qwen4PleBufferArgument::CommitConvAcceptedTokenCounts,
        Qwen4PleBufferArgument::CommitConvInput,
        Qwen4PleBufferArgument::CommitConvSequenceSlots,
        Qwen4PleBufferArgument::CommitConvSequenceTokenStarts,
        Qwen4PleBufferArgument::CommitConvStates,
        Qwen4PleBufferArgument::DequantizeFp8Bytes,
        Qwen4PleBufferArgument::DequantizeOutputRows,
        Qwen4PleBufferArgument::SignedSqrtGateNormedKeys,
        Qwen4PleBufferArgument::SignedSqrtGateNormedQueries,
        Qwen4PleBufferArgument::SignedSqrtGateValueRows,
        Qwen4PleBufferArgument::SignedSqrtGateOutputRows,
        Qwen4PleBufferArgument::DilatedConvInput,
        Qwen4PleBufferArgument::DilatedConvGatedValue,
        Qwen4PleBufferArgument::DilatedConvWeight,
        Qwen4PleBufferArgument::DilatedConvStates,
        Qwen4PleBufferArgument::DilatedConvSequenceSlots,
        Qwen4PleBufferArgument::DilatedConvSequenceTokenStarts,
        Qwen4PleBufferArgument::DilatedConvSequenceTokenCounts,
        Qwen4PleBufferArgument::DilatedConvResidualHiddenStates,
    ] {
        assert_ne!(argument.to_string(), "");
    }

    for rejected_launch in [
        Qwen4PleLaunch::DequantizeFp8NgramRows(DequantizeFp8NgramRows {
            fp8_bytes: *tiny,
            weight_scale: 1.0_f32,
            embedding_dim: eight,
            token_count: four,
            output_rows: *big,
        }),
        Qwen4PleLaunch::SignedSqrtGate(SignedSqrtGate {
            normed_keys: *tiny,
            normed_queries: *big,
            value_rows: *big,
            stream_count: four,
            hidden_size: eight,
            token_count: four,
            gated_value_output: *big,
        }),
        Qwen4PleLaunch::CommitPleConvolutionHistory(CommitPleConvolutionHistory {
            conv_input: *tiny,
            conv_states: *big,
            sequence_slots: *big,
            sequence_token_starts: *big,
            accepted_token_counts: *big,
            channel_count: eight,
            kernel_size: four,
            dilation: NonZeroU32::new(3).unwrap(),
            slot_count: one,
            sequence_count: one,
            total_token_count: four,
        }),
        Qwen4PleLaunch::DilatedConv1dSiluAdd(DilatedConv1dSiluAdd {
            conv_input: *tiny,
            gated_value: *big,
            conv_weight: *big,
            conv_states: *big,
            sequence_slots: *big,
            sequence_token_starts: *big,
            sequence_token_counts: *big,
            channel_count: eight,
            kernel_size: four,
            dilation: NonZeroU32::new(3).unwrap(),
            slot_count: one,
            sequence_count: one,
            total_token_count: four,
            residual_hidden_states: *big,
            defer_state_update: false,
        }),
    ] {
        assert!(matches!(
            kernels.launch_on_stream(
                &device,
                &stream,
                &rejected_launch,
                DependentLaunch::AtCompletion,
            ),
            Err(Qwen4PleKernelsError::BufferArgumentRejected(_))
        ));
    }

    device.free_memory(big).unwrap();
    device.free_memory(tiny).unwrap();
    stream.destroy(&device).unwrap();
    kernels.unload(&device).unwrap();
    device.close().unwrap();
    assert!(CudaDevice::verify_only_visible_released().is_ok());
}

#[test]
fn qwen4_ple_kernels_reject_overflow_and_bad_conv_geometry() {
    let device = CudaDevice::open_only_visible().unwrap();
    let stream = CudaStream::new(&device).unwrap();
    let kernels = Qwen4PleKernels::load(&device).unwrap();
    let big = device.allocate_memory(4096).unwrap();
    let four = NonZeroU32::new(4).unwrap();
    let eight = NonZeroU32::new(8).unwrap();
    let one = NonZeroU32::new(1).unwrap();

    assert!(matches!(
        kernels.launch_on_stream(
            &device,
            &stream,
            &Qwen4PleLaunch::SignedSqrtGate(SignedSqrtGate {
                normed_keys: *big,
                normed_queries: *big,
                value_rows: *big,
                stream_count: NonZeroU32::MAX,
                hidden_size: eight,
                token_count: four,
                gated_value_output: *big,
            }),
            DependentLaunch::AtCompletion,
        ),
        Err(Qwen4PleKernelsError::GridCountOverflow)
    ));
    assert!(matches!(
        kernels.launch_on_stream(
            &device,
            &stream,
            &Qwen4PleLaunch::DilatedConv1dSiluAdd(DilatedConv1dSiluAdd {
                conv_input: *big,
                gated_value: *big,
                conv_weight: *big,
                conv_states: *big,
                sequence_slots: *big,
                sequence_token_starts: *big,
                sequence_token_counts: *big,
                channel_count: eight,
                kernel_size: NonZeroU32::new(9).unwrap(),
                dilation: NonZeroU32::new(3).unwrap(),
                slot_count: one,
                sequence_count: one,
                total_token_count: four,
                residual_hidden_states: *big,
                defer_state_update: false,
            }),
            DependentLaunch::AtCompletion,
        ),
        Err(Qwen4PleKernelsError::ConvGeometryUnsupported {
            kernel_size: 9,
            dilation: 3,
        })
    ));
    assert!(matches!(
        kernels.launch_on_stream(
            &device,
            &stream,
            &Qwen4PleLaunch::CommitPleConvolutionHistory(CommitPleConvolutionHistory {
                conv_input: *big,
                conv_states: *big,
                sequence_slots: *big,
                sequence_token_starts: *big,
                accepted_token_counts: *big,
                channel_count: eight,
                kernel_size: NonZeroU32::new(9).unwrap(),
                dilation: NonZeroU32::new(3).unwrap(),
                slot_count: one,
                sequence_count: one,
                total_token_count: four,
            }),
            DependentLaunch::AtCompletion,
        ),
        Err(Qwen4PleKernelsError::ConvGeometryUnsupported {
            kernel_size: 9,
            dilation: 3,
        })
    ));

    device.free_memory(big).unwrap();
    stream.destroy(&device).unwrap();
    kernels.unload(&device).unwrap();
    device.close().unwrap();
    assert!(CudaDevice::verify_only_visible_released().is_ok());
}
