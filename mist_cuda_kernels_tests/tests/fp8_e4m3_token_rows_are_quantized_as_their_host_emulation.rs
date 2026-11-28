use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels_tests::fp8_e4m3_linear_rows_case::Fp8E4m3LinearRowsCase;
use mist_cuda_kernels_tests::kernel_case_device_memory::KernelCaseDeviceMemory;

#[test]
fn fp8_e4m3_token_rows_are_quantized_as_their_host_emulation() {
    let input_column_count = NonZeroU32::new(1500).unwrap();
    let mut case = Fp8E4m3LinearRowsCase::seeded(
        NonZeroU32::new(4).unwrap(),
        input_column_count,
        NonZeroU32::MIN,
    )
    .unwrap();
    let row_width = usize::try_from(input_column_count.get()).unwrap();

    case.input_rows[..row_width].fill(0.0);
    case.input_rows[row_width] = f32::INFINITY;
    case.input_rows[2 * row_width] = -1.0e-30;
    case.input_rows[2 * row_width + 1] = 3.0e38;

    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();

    assert_eq!(
        case.kernel_quantized_rows(
            KernelCaseDeviceMemory {
                device: kernels.device(),
            },
            &kernels
        )
        .unwrap(),
        case.host_quantized_rows().unwrap()
    );
}
