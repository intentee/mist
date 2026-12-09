use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_cuda_driver_api::cuda_status::CudaStatus;
use mist_cuda_loaded_kernels::launch_shape::LaunchShape;
use mist_cuda_loaded_kernels::loaded_cuda_kernels::LoadedCudaKernels;
use mist_cuda_loaded_kernels::loaded_cuda_kernels_error::LoadedCudaKernelsError;
use mist_cuda_loaded_kernels::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_loaded_kernels_tests::trapping_kernel::TrappingKernel;

const TRAP: PlannedKernelLaunch<TrappingKernel> = PlannedKernelLaunch {
    kernel: TrappingKernel::Trap,
    shape: LaunchShape {
        block_count_x: 1,
        block_count_y: 1,
        threads_per_block: 1,
    },
};

#[test]
fn kernels_unloaded_after_a_trapped_one_report_their_first_module_not_unloaded() {
    let device = CudaDevice::open(0).unwrap();
    let kernels = LoadedCudaKernels::<TrappingKernel>::load(&device).unwrap();

    kernels
        .launch_and_await(&device, TRAP, &mut [])
        .unwrap_err();

    assert!(matches!(
        kernels.unload(&device),
        Err(LoadedCudaKernelsError::ModuleNotUnloaded {
            kernel: TrappingKernel::Trap,
            source: CudaDriverError::ModuleNotUnloaded(CudaStatus { code: 719 })
        })
    ));
}
