use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernels::add_rms_norm_and_quantize_rows::AddRmsNormAndQuantizeRows;
use mist_cuda_kernels::add_rms_norm_rows::AddRmsNormRows;
use mist_cuda_kernels::cuda_kernel::CudaKernel;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::cuda_kernels_error::CudaKernelsError;
use mist_cuda_kernels::kernel_buffer_argument::KernelBufferArgument;
use mist_cuda_kernels::normalized_rows_quantization::NormalizedRowsQuantization;
use mist_cuda_quantized_activation_row_formats::fp8_e4m3_activation_rows_and_row_scales::Fp8E4m3ActivationRowsAndRowScales;

#[test]
fn add_rms_norm_and_quantize_fp8_e4m3_rows_whose_code_rows_are_not_vector_aligned_are_rejected() {
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
    let allocation = kernels.device().allocate_memory(128).unwrap();

    assert!(matches!(
        kernels.add_rms_norm_and_quantize_rows(AddRmsNormAndQuantizeRows {
            norm: AddRmsNormRows {
                residual_rows: *allocation,
                branch_rows: *allocation,
                sum_rows: *allocation,
                scale: *allocation,
                epsilon: 1e-6,
                token_count: NonZeroU32::MIN,
                column_count: NonZeroU32::new(8).unwrap(),
                normalized_rows: *allocation,
            },
            quantization: NormalizedRowsQuantization::Fp8E4m3(Fp8E4m3ActivationRowsAndRowScales {
                code_rows: allocation.sub_region(4, 8).unwrap(),
                row_scales: *allocation,
            }),
        }),
        Err(CudaKernelsError::RmsNormArgumentNotVectorAligned {
            kernel: CudaKernel::AddRmsNormAndQuantizeFp8E4m3Rows,
            argument: KernelBufferArgument::AddRmsNormAndQuantizeRowsFp8E4m3CodeRows,
            alignment_bytes: 8,
        })
    ));
}
