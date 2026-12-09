use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernel_families_tests::nvfp4_linear_rows_case::Nvfp4LinearRowsCase;

#[test]
fn nvfp4_linear_rows_whose_block_scale_rows_are_not_whole_chunks_equal_their_tensor_core_emulation()
{
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let case = Nvfp4LinearRowsCase::seeded(
        NonZeroU32::new(75).unwrap(),
        NonZeroU32::new(320).unwrap(),
        NonZeroU32::new(150).unwrap(),
    )
    .unwrap();

    assert_eq!(
        case.kernel_output_bytes(
            KernelCaseDeviceMemory {
                device: kernels.device(),
            },
            &kernels,
        )
        .unwrap(),
        case.tensor_core_output_bytes().unwrap()
    );
}
