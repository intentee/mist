use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_family::grid_and_block_dimensions::GridAndBlockDimensions;
use mist_cuda_kernel_family::loaded_cuda_kernel_family::LoadedCudaKernelFamily;
use mist_cuda_kernel_family::loaded_cuda_kernel_family_error::LoadedCudaKernelFamilyError;
use mist_cuda_kernel_family::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_kernel_family_tests::kernel_past_its_ordinal::KernelPastItsOrdinal;

#[test]
fn a_kernel_past_its_ordinal_is_not_launched() {
    let device = CudaDevice::open(0).unwrap();
    let kernels = LoadedCudaKernelFamily::<KernelPastItsOrdinal>::load(&device).unwrap();

    assert!(matches!(
        kernels.launch(
            &device,
            PlannedKernelLaunch {
                kernel: KernelPastItsOrdinal::OrdinalPastTheLoadedKernels,
                shape: GridAndBlockDimensions {
                    block_count_x: 1,
                    block_count_y: 1,
                    threads_per_block: 1,
                },
            },
            &mut [],
        ),
        Err(LoadedCudaKernelFamilyError::KernelAbsentFromLoadedKernels {
            kernel: KernelPastItsOrdinal::OrdinalPastTheLoadedKernels
        })
    ));
}
