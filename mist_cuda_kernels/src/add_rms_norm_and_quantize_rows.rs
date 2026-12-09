use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_nvfp4_token_quantization::nvfp4_input_global_scale::Nvfp4InputGlobalScale;

use crate::add_rms_norm_rows::AddRmsNormRows;
use crate::buffer_requirement::BufferRequirement;
use crate::constants::BF16_ELEMENTS_PER_VECTOR_LOAD;
use crate::count_expression::CountExpression;
use crate::cuda_kernel::CudaKernel;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::fp8_e4m3_token_rows::Fp8E4m3TokenRows;
use crate::kernel_buffer_argument::KernelBufferArgument;
use crate::normalized_rows_quantization::NormalizedRowsQuantization;
use crate::nvfp4_row_quantization::Nvfp4RowQuantization;
use crate::without_buffers::WithoutBuffers;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AddRmsNormAndQuantizeRows<TCount = NonZeroU32> {
    pub norm: AddRmsNormRows<TCount>,
    pub quantization: NormalizedRowsQuantization,
}

impl<TCount: CountExpression> AddRmsNormAndQuantizeRows<TCount> {
    #[must_use]
    pub fn resolve(self, counts: &TCount::RoundCounts) -> AddRmsNormAndQuantizeRows {
        let Self { norm, quantization } = self;

        AddRmsNormAndQuantizeRows {
            norm: norm.resolve(counts),
            quantization,
        }
    }
}

impl AddRmsNormAndQuantizeRows {
    pub(crate) const fn kernel(&self) -> CudaKernel {
        match self.quantization {
            NormalizedRowsQuantization::Fp8E4m3(_) => CudaKernel::AddRmsNormAndQuantizeFp8E4m3Rows,
            NormalizedRowsQuantization::Nvfp4 { .. } => CudaKernel::AddRmsNormAndQuantizeNvfp4Rows,
        }
    }

    pub(crate) fn validate(&self) -> Result<(), CudaKernelsError> {
        let &Self {
            norm:
                norm @ AddRmsNormRows {
                    token_count,
                    column_count,
                    normalized_rows,
                    ..
                },
            quantization,
        } = self;
        let fp8_e4m3_code_bytes_per_vector = BF16_ELEMENTS_PER_VECTOR_LOAD.get();

        norm.validate_for_kernel(self.kernel())
            .and_then(|()| match quantization {
                NormalizedRowsQuantization::Fp8E4m3(Fp8E4m3TokenRows {
                    code_rows,
                    token_scales,
                }) => code_rows
                    .device_pointer
                    .is_multiple_of(u64::from(fp8_e4m3_code_bytes_per_vector))
                    .then_some(())
                    .ok_or(CudaKernelsError::RmsNormArgumentNotVectorAligned {
                        kernel: CudaKernel::AddRmsNormAndQuantizeFp8E4m3Rows,
                        argument: KernelBufferArgument::AddRmsNormAndQuantizeRowsFp8E4m3CodeRows,
                        alignment_bytes: fp8_e4m3_code_bytes_per_vector,
                    })
                    .and_then(|()| {
                        [
                BufferRequirement {
                    argument: KernelBufferArgument::AddRmsNormAndQuantizeRowsFp8E4m3CodeRows,
                    allocation: code_rows,
                    required_byte_count: checked_region_byte_count(
                        &[token_count.get(), column_count.get()],
                        size_of::<u8>(),
                    ),
                },
                BufferRequirement {
                    argument: KernelBufferArgument::AddRmsNormAndQuantizeRowsFp8E4m3TokenScales,
                    allocation: token_scales,
                    required_byte_count: checked_region_byte_count(
                        &[token_count.get()],
                        size_of::<f32>(),
                    ),
                },
            ]
            .into_iter()
            .try_for_each(BufferRequirement::ensure_satisfied)
                    }),
                NormalizedRowsQuantization::Nvfp4 {
                    input_global_scale,
                    quantized_rows,
                    row_bytes,
                } => {
                    let row_bytes_column_count = row_bytes.columns();

                    (row_bytes_column_count == column_count)
                        .then_some(())
                        .ok_or(
                            CudaKernelsError::AddRmsNormAndQuantizeNvfp4RowBytesNotOfNormColumns {
                                norm_column_count: column_count,
                                row_bytes_column_count,
                            },
                        )
                        .and_then(|()| {
                            Nvfp4RowQuantization {
                                input_rows: normalized_rows,
                                row_count: token_count,
                                row_bytes,
                                quantized_rows,
                            }
                            .validate([
                                KernelBufferArgument::AddRmsNormRowsNormalizedRows,
                                KernelBufferArgument::AddRmsNormAndQuantizeRowsNvfp4PackedCodeRows,
                                KernelBufferArgument::AddRmsNormAndQuantizeRowsNvfp4BlockScaleRows,
                            ])
                        })
                        .and_then(|()| {
                            let argument =
                            KernelBufferArgument::AddRmsNormAndQuantizeRowsNvfp4InputGlobalScale;

                            BufferRequirement {
                                argument,
                                allocation: input_global_scale,
                                required_byte_count: Some(size_of::<Nvfp4InputGlobalScale>()),
                            }
                            .ensure_satisfied()
                        })
                }
            })
    }
}

impl<TCount> WithoutBuffers for AddRmsNormAndQuantizeRows<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            norm: self.norm.without_buffers(),
            quantization: self.quantization.without_buffers(),
        }
    }
}
