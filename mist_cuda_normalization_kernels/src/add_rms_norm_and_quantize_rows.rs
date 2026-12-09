use std::num::NonZeroU32;

use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;
use mist_cuda_kernel_buffer_argument_checks::constants::BF16_ELEMENTS_PER_VECTOR_ACCESS;
use mist_cuda_quantized_activation_row_formats::fp8_e4m3_activation_rows_and_row_scales::Fp8E4m3ActivationRowsAndRowScales;
use mist_cuda_quantized_activation_row_formats::nvfp4_quantized_rows_layout::Nvfp4QuantizedRowsLayout;
use mist_nvfp4_activation_quantization::nvfp4_input_global_scale::Nvfp4InputGlobalScale;

use crate::add_rms_norm_rows::AddRmsNormRows;
use crate::normalization_buffer_argument::NormalizationBufferArgument;
use crate::normalization_kernel::NormalizationKernel;
use crate::normalization_kernels_error::NormalizationKernelsError;
use crate::normalized_rows_quantization::NormalizedRowsQuantization;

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
    pub(crate) const fn kernel(&self) -> NormalizationKernel {
        match self.quantization {
            NormalizedRowsQuantization::Fp8E4m3(_) => {
                NormalizationKernel::AddRmsNormAndQuantizeFp8E4m3
            }
            NormalizedRowsQuantization::Nvfp4 { .. } => {
                NormalizationKernel::AddRmsNormAndQuantizeNvfp4
            }
        }
    }

    pub(crate) fn validate(&self) -> Result<(), NormalizationKernelsError> {
        let &Self {
            norm:
                norm @ AddRmsNormRows {
                    token_count,
                    column_count,
                    ..
                },
            quantization,
        } = self;
        let fp8_e4m3_code_bytes_per_vector = BF16_ELEMENTS_PER_VECTOR_ACCESS.get();

        norm.validate_for_kernel(self.kernel())
            .and_then(|()| match quantization {
                NormalizedRowsQuantization::Fp8E4m3(Fp8E4m3ActivationRowsAndRowScales {
                    code_rows,
                    row_scales,
                }) => code_rows
                    .device_pointer
                    .is_multiple_of(u64::from(fp8_e4m3_code_bytes_per_vector))
                    .then_some(())
                    .ok_or(NormalizationKernelsError::RmsNormArgumentNotVectorAligned {
                        kernel: NormalizationKernel::AddRmsNormAndQuantizeFp8E4m3,
                        argument: NormalizationBufferArgument::AddRmsNormAndQuantizeRowsFp8E4m3CodeRows,
                        alignment_bytes: fp8_e4m3_code_bytes_per_vector,
                    })
                    .and_then(|()| {
                        [
                BufferArgumentRequiredBytes {
                    argument: NormalizationBufferArgument::AddRmsNormAndQuantizeRowsFp8E4m3CodeRows,
                    allocation: code_rows,
                    required_byte_count: checked_region_byte_count(
                        &[token_count.get(), column_count.get()],
                        size_of::<u8>(),
                    ),
                },
                BufferArgumentRequiredBytes {
                    argument: NormalizationBufferArgument::AddRmsNormAndQuantizeRowsFp8E4m3TokenScales,
                    allocation: row_scales,
                    required_byte_count: checked_region_byte_count(
                        &[token_count.get()],
                        size_of::<f32>(),
                    ),
                },
            ]
            .into_iter()
            .try_for_each(BufferArgumentRequiredBytes::ensure_satisfied)
.map_err(NormalizationKernelsError::BufferArgumentRejected)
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
                            NormalizationKernelsError::AddRmsNormAndQuantizeNvfp4RowBytesNotOfNormColumns {
                                norm_column_count: column_count,
                                row_bytes_column_count,
                            },
                        )
                        .and_then(|()| {
                            Nvfp4QuantizedRowsLayout {
                                row_count: token_count,
                                row_bytes,
                                quantized_rows,
                            }
                            .validate([
                                NormalizationBufferArgument::AddRmsNormAndQuantizeRowsNvfp4PackedCodeRows,
                                NormalizationBufferArgument::AddRmsNormAndQuantizeRowsNvfp4BlockScaleRows,
                            ])
                            .map_err(NormalizationKernelsError::QuantizedActivationRowsRejected)
                        })
                        .and_then(|()| {
                            let argument =
                            NormalizationBufferArgument::AddRmsNormAndQuantizeRowsNvfp4InputGlobalScale;

                            BufferArgumentRequiredBytes {
                                argument,
                                allocation: input_global_scale,
                                required_byte_count: Some(size_of::<Nvfp4InputGlobalScale>()),
                            }
                            .ensure_satisfied()
                            .map_err(NormalizationKernelsError::BufferArgumentRejected)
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
