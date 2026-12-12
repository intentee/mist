use std::num::NonZeroU32;

use mist_batch_dimension_expressions::dependent_launch::DependentLaunch;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_stream::CudaStream;
use mist_cuda_qwen4_hyper_connection_kernels::expand_hyper_streams::ExpandHyperStreams;
use mist_cuda_qwen4_hyper_connection_kernels::grouped_zero_centered_rms_norm_rows::GroupedZeroCenteredRmsNormRows;
use mist_cuda_qwen4_hyper_connection_kernels::hyper_stream_inject::HyperStreamInject;
use mist_cuda_qwen4_hyper_connection_kernels::hyper_stream_mix::HyperStreamMix;
use mist_cuda_qwen4_hyper_connection_kernels::qwen4_hyper_connection_buffer_argument::Qwen4HyperConnectionBufferArgument;
use mist_cuda_qwen4_hyper_connection_kernels::qwen4_hyper_connection_kernels::Qwen4HyperConnectionKernels;
use mist_cuda_qwen4_hyper_connection_kernels::qwen4_hyper_connection_kernels_error::Qwen4HyperConnectionKernelsError;
use mist_cuda_qwen4_hyper_connection_kernels::qwen4_hyper_connection_launch::Qwen4HyperConnectionLaunch;
use mist_cuda_qwen4_hyper_connection_kernels::scale_then_silu_rows::ScaleThenSiluRows;

#[test]
fn qwen4_hyper_connection_buffer_argument_names_are_non_empty() {
    for argument in [
        Qwen4HyperConnectionBufferArgument::ExpandInputRows,
        Qwen4HyperConnectionBufferArgument::ExpandOutputRows,
        Qwen4HyperConnectionBufferArgument::GroupedZeroCenteredRmsNormInputRows,
        Qwen4HyperConnectionBufferArgument::GroupedZeroCenteredRmsNormUnitOffsetWeight,
        Qwen4HyperConnectionBufferArgument::GroupedZeroCenteredRmsNormOutputRows,
        Qwen4HyperConnectionBufferArgument::ScaleThenSiluInputRows,
        Qwen4HyperConnectionBufferArgument::ScaleThenSiluOutputRows,
        Qwen4HyperConnectionBufferArgument::StreamMixLogits,
        Qwen4HyperConnectionBufferArgument::StreamMixNormedStreams,
        Qwen4HyperConnectionBufferArgument::StreamMixOutputRows,
        Qwen4HyperConnectionBufferArgument::StreamInjectInputStreams,
        Qwen4HyperConnectionBufferArgument::StreamInjectBlockOutput,
        Qwen4HyperConnectionBufferArgument::StreamInjectLogits,
        Qwen4HyperConnectionBufferArgument::StreamInjectOutputStreams,
    ] {
        assert_ne!(argument.to_string(), "");
    }
}

#[test]
fn qwen4_hyper_connection_kernels_reject_undersized_buffers_and_grid_overflow() {
    let device = CudaDevice::open_only_visible().unwrap();
    let stream = CudaStream::new(&device).unwrap();
    let kernels = Qwen4HyperConnectionKernels::load(&device).unwrap();
    let tiny = device.allocate_memory(2).unwrap();
    let big = device.allocate_memory(256).unwrap();
    let four = NonZeroU32::new(4).unwrap();
    let eight = NonZeroU32::new(8).unwrap();

    for rejected_launch in [
        Qwen4HyperConnectionLaunch::ExpandHyperStreams(ExpandHyperStreams {
            input_rows: *tiny,
            stream_count: four,
            hidden_size: eight,
            token_count: four,
            output_rows: *big,
        }),
        Qwen4HyperConnectionLaunch::GroupedZeroCenteredRmsNormRows(
            GroupedZeroCenteredRmsNormRows {
                input_rows: *tiny,
                unit_offset_weight: *big,
                epsilon: 1e-6_f64,
                group_count: four,
                group_size: eight,
                token_count: four,
                output_rows: *big,
            },
        ),
        Qwen4HyperConnectionLaunch::ScaleThenSiluRows(ScaleThenSiluRows {
            input_rows: *tiny,
            scale_factor: 0.25_f32,
            column_count: eight,
            token_count: four,
            output_rows: *big,
        }),
        Qwen4HyperConnectionLaunch::HyperStreamMix(HyperStreamMix {
            mix_logits: *tiny,
            normed_streams: *big,
            stream_count: four,
            hidden_size: eight,
            token_count: four,
            mixed_output: *big,
        }),
        Qwen4HyperConnectionLaunch::HyperStreamInject(HyperStreamInject {
            input_streams: *tiny,
            block_output: *big,
            inject_logits: *big,
            stream_count: four,
            hidden_size: eight,
            token_count: four,
            output_streams: *big,
        }),
    ] {
        assert!(matches!(
            kernels.launch_on_stream(
                &device,
                &stream,
                &rejected_launch,
                DependentLaunch::AtCompletion,
            ),
            Err(Qwen4HyperConnectionKernelsError::BufferArgumentRejected(_))
        ));
    }

    assert!(matches!(
        kernels.launch_on_stream(
            &device,
            &stream,
            &Qwen4HyperConnectionLaunch::GroupedZeroCenteredRmsNormRows(
                GroupedZeroCenteredRmsNormRows {
                    input_rows: *big,
                    unit_offset_weight: *big,
                    epsilon: 1e-6_f64,
                    group_count: NonZeroU32::MAX,
                    group_size: eight,
                    token_count: four,
                    output_rows: *big,
                }
            ),
            DependentLaunch::AtCompletion,
        ),
        Err(Qwen4HyperConnectionKernelsError::GridCountOverflow)
    ));

    device.free_memory(big).unwrap();
    device.free_memory(tiny).unwrap();
    stream.destroy(&device).unwrap();
    kernels.unload(&device).unwrap();
    device.close().unwrap();
    assert!(CudaDevice::verify_only_visible_released().is_ok());
}
