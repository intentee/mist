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
fn kernels_loaded_into_a_context_a_kernel_trapped_in_are_not_loaded() {
    let device = CudaDevice::open(0).unwrap();
    let kernels = LoadedCudaKernels::<TrappingKernel>::load(&device).unwrap();

    kernels
        .launch_and_await(&device, TRAP, &mut [])
        .unwrap_err();

    assert!(matches!(
        LoadedCudaKernels::<TrappingKernel>::load(&device),
        Err(LoadedCudaKernelsError::ModuleNotLoaded {
            kernel: TrappingKernel::Trap,
            source: CudaDriverError::ModuleNotLoaded(CudaStatus { code: 719 })
        })
    ));
}
