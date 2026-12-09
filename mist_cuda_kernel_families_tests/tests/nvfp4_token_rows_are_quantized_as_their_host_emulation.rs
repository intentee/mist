use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernel_families_tests::nvfp4_token_rows_case::Nvfp4TokenRowsCase;
use mist_nvfp4_activation_quantization::nvfp4_input_global_scale::Nvfp4InputGlobalScale;
use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;

#[test]
fn nvfp4_token_rows_are_quantized_as_their_host_emulation() {
    let mut input_rows = (0_u32..3 * 512)
        .map(|index| {
            f32::from(u16::try_from(index.wrapping_mul(7919) % 2001).unwrap()) / 250.0 - 4.0
        })
        .collect::<Vec<f32>>();

    let mut blocks = input_rows.as_chunks_mut::<16>().0.iter_mut();

    blocks.next().unwrap().fill(0.0);
    blocks.next().unwrap()[0] = 1.0e30;
    blocks.next().unwrap().fill(-1.0e-30);
    blocks.next().unwrap()[0] = f32::NAN;
    blocks.next().unwrap()[0] = f32::INFINITY;

    let case = Nvfp4TokenRowsCase {
        input_rows,
        row_count: NonZeroU32::new(3).unwrap(),
        row_bytes: Nvfp4RowBytes::of_input_columns(NonZeroU32::new(512).unwrap()).unwrap(),
        input_global_scale: Nvfp4InputGlobalScale::of_global_scale(131.0),
    };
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
