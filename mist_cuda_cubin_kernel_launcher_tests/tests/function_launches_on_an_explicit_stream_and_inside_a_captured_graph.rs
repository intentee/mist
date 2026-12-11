use mist_cuda_cubin_kernel_launcher::cuda_kernel_family::CudaKernelFamily;
use mist_cuda_cubin_kernel_launcher::dynamic_shared_memory_sizing::DynamicSharedMemorySizing;
use mist_cuda_cubin_kernel_launcher::embedded_kernel_cubin::EmbeddedKernelCubin;
use mist_cuda_cubin_kernel_launcher::grid_and_block_dimensions::GridAndBlockDimensions;
use mist_cuda_cubin_kernel_launcher::loaded_cuda_kernel_family::LoadedCudaKernelFamily;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_cubin_kernel_launcher_tests::kernel_without_dynamic_shared_memory_bytes::KernelWithoutDynamicSharedMemoryBytes;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_stream::CudaStream;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum NoOpKernel {
    NoOp,
}

impl CudaKernelFamily for NoOpKernel {
    fn all() -> &'static [Self] {
        &[Self::NoOp]
    }

    fn image(self) -> EmbeddedKernelCubin {
        let image = KernelWithoutDynamicSharedMemoryBytes::SizedByAnAbsentSymbol.image();
        EmbeddedKernelCubin {
            cubin: image.cubin,
            function_name: image.function_name,
            dynamic_shared_memory: DynamicSharedMemorySizing::Unused,
        }
    }

    fn ordinal(self) -> usize {
        0
    }
}

#[test]
fn function_launches_on_an_explicit_stream_and_inside_a_captured_graph() {
    let device = CudaDevice::open_only_visible().unwrap();
    let family = LoadedCudaKernelFamily::<NoOpKernel>::load(&device).unwrap();
    let stream = CudaStream::new(&device).unwrap();
    let planned = PlannedKernelLaunch {
        kernel: NoOpKernel::NoOp,
        shape: GridAndBlockDimensions {
            block_count_x: 1,
            block_count_y: 1,
            threads_per_block: 1,
        },
    };

    family
        .launch_on_stream(&device, &stream, planned, &mut [])
        .unwrap();
    stream.synchronize(&device).unwrap();

    stream.begin_capture(&device).unwrap();
    family
        .launch_on_stream(&device, &stream, planned, &mut [])
        .unwrap();
    let graph = stream.end_capture(&device).unwrap();
    let executable_graph = graph.instantiate(&device).unwrap();

    stream.launch_graph(&device, &executable_graph).unwrap();
    stream.synchronize(&device).unwrap();

    executable_graph.destroy(&device).unwrap();
    graph.destroy(&device).unwrap();
    stream.destroy(&device).unwrap();
    family.unload(&device).unwrap();
    device.close().unwrap();

    assert!(CudaDevice::verify_only_visible_released().is_ok());
}
