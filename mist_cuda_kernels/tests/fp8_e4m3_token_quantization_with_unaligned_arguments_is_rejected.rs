use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::cuda_kernels_error::CudaKernelsError;
use mist_cuda_kernels::kernel_buffer_argument::KernelBufferArgument;
use mist_cuda_kernels::quantize_fp8_e4m3_token_rows::QuantizeFp8E4m3TokenRows;
use mist_cuda_quantized_activation_row_formats::fp8_e4m3_activation_rows_and_row_scales::Fp8E4m3ActivationRowsAndRowScales;

#[test]
fn fp8_e4m3_token_quantization_with_unaligned_arguments_is_rejected() {
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
    let allocation = kernels.device().allocate_memory(64).unwrap();
    let unaligned = allocation.sub_region(2, 32).unwrap();
    let rejected_argument =
        |input_rows: CudaDeviceRegion, code_rows: CudaDeviceRegion| match kernels
            .quantize_fp8_e4m3_token_rows(QuantizeFp8E4m3TokenRows {
                input_rows,
                token_count: NonZeroU32::MIN,
                column_count: NonZeroU32::new(8).unwrap(),
                quantized_rows: Fp8E4m3ActivationRowsAndRowScales {
                    code_rows,
                    row_scales: *allocation,
                },
            }) {
            Err(CudaKernelsError::QuantizeFp8E4m3TokenRowsArgumentNotVectorAligned {
                argument,
            }) => Some(argument),
            _ => None,
        };

    assert_eq!(
        [
            rejected_argument(unaligned, *allocation),
            rejected_argument(*allocation, unaligned),
        ],
        [
            Some(KernelBufferArgument::QuantizeFp8E4m3TokenRowsInputRows),
            Some(KernelBufferArgument::QuantizeFp8E4m3TokenRowsCodeRows),
        ]
    );
}
