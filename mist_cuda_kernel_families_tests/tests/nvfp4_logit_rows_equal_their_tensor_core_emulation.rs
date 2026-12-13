use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernel_families_tests::nvfp4_linear_rows_case::Nvfp4LinearRowsCase;

#[test]
fn nvfp4_logit_rows_equal_their_tensor_core_emulation() {
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let memory = KernelCaseDeviceMemory {
        device: kernels.device(),
    };

    for (row_count, input_columns) in [(5, 1280), (20, 1280), (75, 1280), (75, 1152)] {
        let case = Nvfp4LinearRowsCase::seeded(
            NonZeroU32::new(row_count).unwrap(),
            NonZeroU32::new(input_columns).unwrap(),
            NonZeroU32::new(150).unwrap(),
        )
        .unwrap();

        assert_eq!(
            case.kernel_logit_output_bytes(memory, &kernels).unwrap(),
            case.tensor_core_logit_output_bytes().unwrap()
        );
    }
}
