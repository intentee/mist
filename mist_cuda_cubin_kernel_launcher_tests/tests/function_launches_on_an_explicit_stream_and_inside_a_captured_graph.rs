use mist_cuda_cubin_kernel_launcher::cuda_kernel_family::CudaKernelFamily;
use mist_cuda_cubin_kernel_launcher_tests::kernel_without_dynamic_shared_memory_bytes::KernelWithoutDynamicSharedMemoryBytes;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_kernel_execution_configuration::CudaKernelExecutionConfiguration;
use mist_cuda_driver_api::cuda_module::CudaModule;
use mist_cuda_driver_api::cuda_stream::CudaStream;

#[test]
fn function_launches_on_an_explicit_stream_and_inside_a_captured_graph() {
    let device = CudaDevice::open_only_visible().unwrap();
    device.make_current().unwrap();
    let image = KernelWithoutDynamicSharedMemoryBytes::SizedByAnAbsentSymbol.image();
    let module = CudaModule::loaded(image.cubin).unwrap();
    let function = module.function(image.function_name).unwrap();
    let stream = CudaStream::new(&device).unwrap();
    let config = CudaKernelExecutionConfiguration {
        block_count_x: 1,
        block_count_y: 1,
        threads_per_block: 1,
        dynamic_shared_memory_bytes: 0,
    };

    function
        .launch_as_programmatic_dependent_on_stream(&device, &stream, config, &mut [])
        .unwrap();
    stream.synchronize(&device).unwrap();

    stream.begin_capture(&device).unwrap();
    function
        .launch_as_programmatic_dependent_on_stream(&device, &stream, config, &mut [])
        .unwrap();
    let graph = stream.end_capture(&device).unwrap();
    let executable_graph = graph.instantiate(&device).unwrap();

    stream.launch_graph(&device, &executable_graph).unwrap();
    stream.synchronize(&device).unwrap();

    executable_graph.destroy(&device).unwrap();
    graph.destroy(&device).unwrap();
    stream.destroy(&device).unwrap();
    module.unload().unwrap();
    device.close().unwrap();

    assert!(CudaDevice::verify_only_visible_released().is_ok());
}
