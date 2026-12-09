use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_loaded_kernels::launch_shape::LaunchShape;
use mist_cuda_loaded_kernels::loaded_cuda_kernels::LoadedCudaKernels;
use mist_cuda_loaded_kernels::loaded_cuda_kernels_error::LoadedCudaKernelsError;
use mist_cuda_loaded_kernels::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_loaded_kernels_tests::kernel_past_its_ordinal::KernelPastItsOrdinal;

#[test]
fn a_kernel_past_its_ordinal_is_not_launched() {
    let device = CudaDevice::open(0).unwrap();
    let kernels = LoadedCudaKernels::<KernelPastItsOrdinal>::load(&device).unwrap();

    assert!(matches!(
        kernels.launch(
            &device,
            PlannedKernelLaunch {
                kernel: KernelPastItsOrdinal::OrdinalPastTheLoadedKernels,
                shape: LaunchShape {
                    block_count_x: 1,
                    block_count_y: 1,
                    threads_per_block: 1,
                },
            },
            &mut [],
        ),
        Err(LoadedCudaKernelsError::KernelAbsentFromLoadedKernels {
            kernel: KernelPastItsOrdinal::OrdinalPastTheLoadedKernels
        })
    ));
}
