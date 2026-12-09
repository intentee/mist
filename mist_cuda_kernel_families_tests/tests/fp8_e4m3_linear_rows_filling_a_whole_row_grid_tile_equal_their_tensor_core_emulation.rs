use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::fp8_e4m3_linear_rows_case::Fp8E4m3LinearRowsCase;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;

#[test]
fn fp8_e4m3_linear_rows_filling_a_whole_row_grid_tile_equal_their_tensor_core_emulation() {
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let case = Fp8E4m3LinearRowsCase::seeded(
        NonZeroU32::new(128).unwrap(),
        NonZeroU32::new(1520).unwrap(),
        NonZeroU32::new(40).unwrap(),
    )
    .unwrap();

    assert_eq!(
        case.kernel_output_rows(
            KernelCaseDeviceMemory {
                device: kernels.device(),
            },
            &kernels,
        )
        .unwrap(),
        case.tensor_core_output_rows().unwrap()
    );
}
