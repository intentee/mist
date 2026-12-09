use std::num::NonZeroU32;

use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;

use crate::normalization_buffer_argument::NormalizationBufferArgument;
use crate::normalization_kernels_error::NormalizationKernelsError;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GatedRmsNormRows<TCount = NonZeroU32> {
    pub input_rows: CudaDeviceRegion,
    pub gate_rows: CudaDeviceRegion,
    pub scale: CudaDeviceRegion,
    pub epsilon: f64,
    pub token_count: TCount,
    pub heads_per_token: NonZeroU32,
    pub column_count: NonZeroU32,
    pub output_rows: CudaDeviceRegion,
}

impl<TCount: CountExpression> GatedRmsNormRows<TCount> {
    #[must_use]
    pub fn resolve(self, counts: &TCount::RoundCounts) -> GatedRmsNormRows {
        let Self {
            input_rows,
            gate_rows,
            scale,
            epsilon,
            token_count,
            heads_per_token,
            column_count,
            output_rows,
        } = self;

        GatedRmsNormRows {
            input_rows,
            gate_rows,
            scale,
            epsilon,
            token_count: token_count.resolve(counts),
            heads_per_token,
            column_count,
            output_rows,
        }
    }
}

impl GatedRmsNormRows {
    pub(crate) fn validate(&self) -> Result<(), NormalizationKernelsError> {
        let &Self {
            input_rows,
            gate_rows,
            scale,
            token_count,
            heads_per_token,
            column_count,
            output_rows,
            ..
        } = self;

        let [token_count, heads_per_token, column_count] =
            [token_count.get(), heads_per_token.get(), column_count.get()];
        let rows_byte_count = checked_region_byte_count(
            &[token_count, heads_per_token, column_count],
            size_of::<u16>(),
        );

        [
            BufferArgumentRequiredBytes {
                argument: NormalizationBufferArgument::GatedRmsNormRowsInputRows,
                allocation: input_rows,
                required_byte_count: rows_byte_count,
            },
            BufferArgumentRequiredBytes {
                argument: NormalizationBufferArgument::GatedRmsNormRowsGateRows,
                allocation: gate_rows,
                required_byte_count: rows_byte_count,
            },
            BufferArgumentRequiredBytes {
                argument: NormalizationBufferArgument::GatedRmsNormRowsOutputRows,
                allocation: output_rows,
                required_byte_count: rows_byte_count,
            },
            BufferArgumentRequiredBytes {
                argument: NormalizationBufferArgument::GatedRmsNormRowsScale,
                allocation: scale,
                required_byte_count: checked_region_byte_count(&[column_count], size_of::<f32>()),
            },
        ]
        .into_iter()
        .try_for_each(BufferArgumentRequiredBytes::ensure_satisfied)
        .map_err(NormalizationKernelsError::BufferArgumentRejected)
    }
}

impl<TCount> WithoutBuffers for GatedRmsNormRows<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            input_rows: self.input_rows.without_buffers(),
            gate_rows: self.gate_rows.without_buffers(),
            scale: self.scale.without_buffers(),
            output_rows: self.output_rows.without_buffers(),
            ..self
        }
    }
}
