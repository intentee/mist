use std::num::NonZeroU32;

use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_cuda_cubin_kernel_launcher::constants::MAX_THREADS_PER_BLOCK;
use mist_cuda_cubin_kernel_launcher::fixed_launch_shape::FixedLaunchShape;
use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;
use mist_cuda_kernel_buffer_argument_checks::constants::BF16_ELEMENTS_PER_VECTOR_ACCESS;
use mist_cuda_kernel_buffer_argument_checks::row_buffer_sixteen_byte_access_check::RowBufferSixteenByteAccessCheck;
use mist_cuda_quantized_activation_row_formats::fp8_e4m3_activation_rows_and_row_scales::Fp8E4m3ActivationRowsAndRowScales;

use crate::activation_quantization_buffer_argument::ActivationQuantizationBufferArgument;
use crate::activation_quantization_kernels_error::ActivationQuantizationKernelsError;
use crate::constants::FP8_E4M3_TOKEN_QUANTIZATION_MAX_INPUT_VECTORS_PER_THREAD;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct QuantizeFp8E4m3TokenRows<TCount = NonZeroU32> {
    pub input_rows: CudaDeviceRegion,
    pub token_count: TCount,
    pub column_count: NonZeroU32,
    pub quantized_rows: Fp8E4m3ActivationRowsAndRowScales,
}

impl<TCount: CountExpression> QuantizeFp8E4m3TokenRows<TCount> {
    #[must_use]
    pub fn resolve(self, counts: &TCount::RoundCounts) -> QuantizeFp8E4m3TokenRows {
        let Self {
            input_rows,
            token_count,
            column_count,
            quantized_rows,
        } = self;

        QuantizeFp8E4m3TokenRows {
            input_rows,
            token_count: token_count.resolve(counts),
            column_count,
            quantized_rows,
        }
    }
}

impl QuantizeFp8E4m3TokenRows {
    pub(crate) const fn fixed_launch_shape(&self) -> FixedLaunchShape {
        FixedLaunchShape::block_per_row_in_whole_warps(
            self.column_count.div_ceil(BF16_ELEMENTS_PER_VECTOR_ACCESS),
        )
    }

    pub(crate) fn validate(&self) -> Result<(), ActivationQuantizationKernelsError> {
        self.ensure_vector_loads()
            .and_then(|()| self.ensure_buffers())
    }

    fn ensure_buffers(&self) -> Result<(), ActivationQuantizationKernelsError> {
        let &Self {
            input_rows,
            token_count,
            column_count,
            quantized_rows:
                Fp8E4m3ActivationRowsAndRowScales {
                    code_rows,
                    row_scales,
                },
        } = self;

        [
            BufferArgumentRequiredBytes {
                argument: ActivationQuantizationBufferArgument::QuantizeFp8E4m3TokenRowsInputRows,
                allocation: input_rows,
                required_byte_count: checked_region_byte_count(
                    &[token_count.get(), column_count.get()],
                    size_of::<u16>(),
                ),
            },
            BufferArgumentRequiredBytes {
                argument: ActivationQuantizationBufferArgument::QuantizeFp8E4m3TokenRowsCodeRows,
                allocation: code_rows,
                required_byte_count: checked_region_byte_count(
                    &[token_count.get(), column_count.get()],
                    size_of::<u8>(),
                ),
            },
            BufferArgumentRequiredBytes {
                argument: ActivationQuantizationBufferArgument::QuantizeFp8E4m3TokenRowsTokenScales,
                allocation: row_scales,
                required_byte_count: checked_region_byte_count(
                    &[token_count.get()],
                    size_of::<f32>(),
                ),
            },
        ]
        .into_iter()
        .try_for_each(BufferArgumentRequiredBytes::ensure_satisfied)
        .map_err(ActivationQuantizationKernelsError::BufferArgumentRejected)
    }

    fn ensure_vector_loads(&self) -> Result<(), ActivationQuantizationKernelsError> {
        let &Self {
            input_rows,
            column_count,
            quantized_rows: Fp8E4m3ActivationRowsAndRowScales { code_rows, .. },
            ..
        } = self;
        let max_column_count = MAX_THREADS_PER_BLOCK
            .saturating_mul(FP8_E4M3_TOKEN_QUANTIZATION_MAX_INPUT_VECTORS_PER_THREAD)
            .saturating_mul(BF16_ELEMENTS_PER_VECTOR_ACCESS.get());
        let fp8_e4m3_code_bytes_per_vector = u64::from(BF16_ELEMENTS_PER_VECTOR_ACCESS.get());
        let argument_not_vector_aligned = |argument| {
            ActivationQuantizationKernelsError::QuantizeFp8E4m3TokenRowsArgumentNotVectorAligned {
                argument,
            }
        };

        column_count
            .get()
            .is_multiple_of(BF16_ELEMENTS_PER_VECTOR_ACCESS.get())
            .then_some(())
            .ok_or_else(
                || ActivationQuantizationKernelsError::QuantizeFp8E4m3TokenRowsColumnCountNotWholeVectors {
                    column_count: column_count.get(),
                    columns_per_vector: BF16_ELEMENTS_PER_VECTOR_ACCESS.get(),
                },
            )
            .and_then(|()| {
                (column_count.get() <= max_column_count)
                    .then_some(())
                    .ok_or_else(|| {
                        ActivationQuantizationKernelsError::QuantizeFp8E4m3TokenRowsColumnsPastThreadBlockCapacity {
                            column_count: column_count.get(),
                            max_column_count,
                        }
                    })
            })
            .and_then(|()| {
                RowBufferSixteenByteAccessCheck {
                    rows: input_rows,
                    row_element_count: column_count,
                    element_byte_count: size_of::<u16>(),
                }
                .admits_sixteen_byte_access()
                .then_some(())
                .ok_or_else(|| {
                    argument_not_vector_aligned(
                        ActivationQuantizationBufferArgument::QuantizeFp8E4m3TokenRowsInputRows,
                    )
                })
            })
            .and_then(|()| {
                code_rows
                    .device_pointer
                    .is_multiple_of(fp8_e4m3_code_bytes_per_vector)
                    .then_some(())
                    .ok_or_else(|| {
                        argument_not_vector_aligned(
                            ActivationQuantizationBufferArgument::QuantizeFp8E4m3TokenRowsCodeRows,
                        )
                    })
            })
    }
}

impl<TCount> WithoutBuffers for QuantizeFp8E4m3TokenRows<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            input_rows: self.input_rows.without_buffers(),
            quantized_rows: self.quantized_rows.without_buffers(),
            ..self
        }
    }
}
