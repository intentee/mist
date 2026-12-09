use mist_cuda_cubin_kernel_launcher::grid_and_block_dimensions::GridAndBlockDimensions;
use mist_cuda_cubin_kernel_launcher::loaded_cuda_kernel_family::LoadedCudaKernelFamily;
use mist_cuda_cubin_kernel_launcher::loaded_cuda_kernel_family_error::LoadedCudaKernelFamilyError;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_cubin_kernel_launcher_tests::trapping_kernel::TrappingKernel;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_cuda_driver_api::cuda_status::CudaStatus;

const TRAP: PlannedKernelLaunch<TrappingKernel> = PlannedKernelLaunch {
    kernel: TrappingKernel::Trap,
    shape: GridAndBlockDimensions {
        block_count_x: 1,
        block_count_y: 1,
        threads_per_block: 1,
    },
};

#[test]
fn kernels_unloaded_after_a_trapped_one_report_their_first_module_not_unloaded() {
    let device = CudaDevice::open(0).unwrap();
    let kernels = LoadedCudaKernelFamily::<TrappingKernel>::load(&device).unwrap();

    kernels.launch(&device, TRAP, &mut []).unwrap();
    kernels
        .await_kernel(&device, TrappingKernel::Trap)
        .unwrap_err();

    assert!(matches!(
        kernels.unload(&device),
        Err(LoadedCudaKernelFamilyError::ModuleNotUnloaded {
            kernel: TrappingKernel::Trap,
            source: CudaDriverError::ModuleNotUnloaded(CudaStatus { code: 719 })
        })
    ));
}
