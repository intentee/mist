use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernels_tests::nvfp4_linear_rows_case::Nvfp4LinearRowsCase;

#[test]
fn nvfp4_linear_row_tiles_project_the_decompressed_weights_exactly() {
    let case = Nvfp4LinearRowsCase::seeded(
        NonZeroU32::MIN.saturating_add(19),
        NonZeroU32::MIN.saturating_add(511),
        NonZeroU32::MIN.saturating_add(1099),
    )
    .unwrap();
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
    let case_device_memory = KernelCaseDeviceMemory {
        device: kernels.device(),
    };

    assert_eq!(
        case.nvfp4_output_rows(case_device_memory, &kernels)
            .unwrap()
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<u64>>(),
        case.decompressed_weight_output_rows(case_device_memory, &kernels)
            .unwrap()
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<u64>>()
    );
}
