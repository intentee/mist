use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::fp8_e4m3_linear_rows_case::Fp8E4m3LinearRowsCase;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;

#[test]
fn fp8_e4m3_token_rows_are_quantized_as_their_host_emulation() {
    let input_column_count = NonZeroU32::new(1504).unwrap();
    let mut case = Fp8E4m3LinearRowsCase::seeded(
        NonZeroU32::new(4).unwrap(),
        input_column_count,
        NonZeroU32::MIN,
    )
    .unwrap();
    let row_width = usize::try_from(input_column_count.get()).unwrap();

    let mut rows = case.input_rows.chunks_exact_mut(row_width);

    rows.next().unwrap().fill(0.0);
    *rows.next().unwrap().first_mut().unwrap() = f32::INFINITY;

    let mut extreme_magnitudes = rows.next().unwrap().iter_mut();

    *extreme_magnitudes.next().unwrap() = -1.0e-30;
    *extreme_magnitudes.next().unwrap() = 3.0e38;

    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();

    assert_eq!(
        case.downloaded_kernel_quantized_rows(
            KernelCaseDeviceMemory {
                device: kernels.device(),
            },
            &kernels
        )
        .unwrap(),
        case.emulated_quantized_rows().unwrap()
    );
}
