use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::buffer_requirement::BufferRequirement;
use crate::count_expression::CountExpression;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::fp8_e4m3_token_rows::Fp8E4m3TokenRows;
use crate::kernel_buffer_argument::KernelBufferArgument;

#[derive(Clone, Copy, Debug)]
pub struct QuantizeFp8E4m3TokenRows<TCount = NonZeroU32> {
    pub input_rows: CudaDeviceRegion,
    pub row_count: TCount,
    pub column_count: NonZeroU32,
    pub quantized_rows: Fp8E4m3TokenRows,
}

impl<TCount: CountExpression> QuantizeFp8E4m3TokenRows<TCount> {
    #[must_use]
    pub fn resolve(self, counts: TCount::Counts) -> QuantizeFp8E4m3TokenRows {
        let Self {
            input_rows,
            row_count,
            column_count,
            quantized_rows,
        } = self;

        QuantizeFp8E4m3TokenRows {
            input_rows,
            row_count: row_count.resolve(counts),
            column_count,
            quantized_rows,
        }
    }
}

impl QuantizeFp8E4m3TokenRows {
    pub(crate) fn validate(&self) -> Result<(), CudaKernelsError> {
        let &Self {
            input_rows,
            row_count,
            column_count,
            quantized_rows:
                Fp8E4m3TokenRows {
                    code_rows,
                    token_scales,
                },
        } = self;

        [
            BufferRequirement {
                argument: KernelBufferArgument::QuantizeFp8E4m3TokenRowsInputRows,
                allocation: input_rows,
                required_byte_count: checked_region_byte_count(
                    &[row_count.get(), column_count.get()],
                    size_of::<u16>(),
                ),
            },
            BufferRequirement {
                argument: KernelBufferArgument::QuantizeFp8E4m3TokenRowsCodeRows,
                allocation: code_rows,
                required_byte_count: checked_region_byte_count(
                    &[row_count.get(), column_count.get()],
                    size_of::<u8>(),
                ),
            },
            BufferRequirement {
                argument: KernelBufferArgument::QuantizeFp8E4m3TokenRowsTokenScales,
                allocation: token_scales,
                required_byte_count: checked_region_byte_count(
                    &[row_count.get()],
                    size_of::<f32>(),
                ),
            },
        ]
        .into_iter()
        .try_for_each(BufferRequirement::ensure_satisfied)
    }
}
