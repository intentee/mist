use std::num::NonZeroU32;

use mist_cuda_dependent_launch::dependent_launch::DependentLaunch;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_stream::CudaStream;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_qwen4_hyper_connection_kernels::add_broadcast_to_hyper_streams::AddBroadcastToHyperStreams;
use mist_cuda_qwen4_hyper_connection_kernels::qwen4_hyper_connection_launch::Qwen4HyperConnectionLaunch;
use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;

#[test]
fn add_broadcast_to_hyper_streams_adds_shared_row_to_every_stream() {
    let kernels = KernelFamilies::load(CudaDevice::open_only_visible().unwrap()).unwrap();
    let device = kernels.device();
    let stream = CudaStream::new(device).unwrap();
    let mem = KernelCaseDeviceMemory { device };

    let tokens = 3_usize;
    let stream_count = 4_usize;
    let hidden = 8_usize;
    let hyper_in: Vec<f32> = (0_u16..96)
        .map(|index| (f32::from(index % 13) - 6.0_f32) * 0.25_f32)
        .collect();
    let broadcast_in: Vec<f32> = (0_u16..24)
        .map(|index| (f32::from(index % 7) - 3.0_f32) * 0.5_f32)
        .collect();

    let hyper_bytes = Bf16Dtype.encode_from_f32(&hyper_in);
    let broadcast_bytes = Bf16Dtype.encode_from_f32(&broadcast_in);
    let hyper_dev = mem.uploaded(&hyper_bytes).unwrap();
    let broadcast_dev = mem.uploaded(&broadcast_bytes).unwrap();
    let output_dev = mem.allocated(tokens * stream_count * hidden * 2).unwrap();

    kernels
        .qwen4_hyper_connection()
        .launch_on_stream(
            device,
            &stream,
            &Qwen4HyperConnectionLaunch::AddBroadcastToHyperStreams(AddBroadcastToHyperStreams {
                stream_rows: *hyper_dev,
                broadcast_rows: *broadcast_dev,
                token_count: NonZeroU32::new(3).unwrap(),
                stream_count: NonZeroU32::new(4).unwrap(),
                hidden_size: NonZeroU32::new(8).unwrap(),
                output_rows: *output_dev,
            }),
            DependentLaunch::AtCompletion,
        )
        .unwrap();
    stream.synchronize(device).unwrap();

    let actual = mem.downloaded(&output_dev, &Bf16Dtype).unwrap();
    let hyper_bf16 = Bf16Dtype.decode_to_f64(&hyper_bytes).unwrap();
    let broadcast_bf16 = Bf16Dtype.decode_to_f64(&broadcast_bytes).unwrap();
    let mut expected = Vec::with_capacity(tokens * stream_count * hidden);
    for token in 0..tokens {
        for s in 0..stream_count {
            for col in 0..hidden {
                let h = *hyper_bf16
                    .get((token * stream_count + s) * hidden + col)
                    .unwrap();
                let b = *broadcast_bf16.get(token * hidden + col).unwrap();
                expected.push(h + b);
            }
        }
    }

    let max_diff = actual
        .iter()
        .zip(expected.iter())
        .map(|(&lhs, &rhs)| (lhs - rhs).abs())
        .fold(0.0_f64, f64::max);
    assert!(max_diff <= 1e-2_f64, "max_diff={max_diff}");

    for alloc in [output_dev, broadcast_dev, hyper_dev] {
        device.free_memory(alloc).unwrap();
    }
    stream.destroy(device).unwrap();
    let released_device = kernels.unload().unwrap();
    released_device.close().unwrap();
    assert!(CudaDevice::verify_only_visible_released().is_ok());
}
