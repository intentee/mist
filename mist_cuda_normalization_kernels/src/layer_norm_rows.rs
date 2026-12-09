use std::num::NonZeroU32;

use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;

use crate::constants::F32_LAYER_NORM_ROWS_FORMAT;
use crate::constants::LAYER_NORM_ROWS_FORMAT;
use crate::layer_norm_input_format::LayerNormInputFormat;
use crate::normalization_kernels_error::NormalizationKernelsError;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LayerNormRows<TCount = NonZeroU32> {
    pub input_rows: CudaDeviceRegion,
    pub weight: CudaDeviceRegion,
    pub bias: CudaDeviceRegion,
    pub epsilon: f64,
    pub row_count: TCount,
    pub column_count: NonZeroU32,
    pub output_rows: CudaDeviceRegion,
}

impl<TCount: CountExpression> LayerNormRows<TCount> {
    #[must_use]
    pub fn resolve(self, counts: &TCount::RoundCounts) -> LayerNormRows {
        let Self {
            input_rows,
            weight,
            bias,
            epsilon,
            row_count,
            column_count,
            output_rows,
        } = self;

        LayerNormRows {
            input_rows,
            weight,
            bias,
            epsilon,
            row_count: row_count.resolve(counts),
            column_count,
            output_rows,
        }
    }
}

impl LayerNormRows {
    pub(crate) fn validate_f32_layer_norm_rows(&self) -> Result<(), NormalizationKernelsError> {
        self.validate_layer_norm(F32_LAYER_NORM_ROWS_FORMAT)
    }

    pub(crate) fn validate_layer_norm_rows(&self) -> Result<(), NormalizationKernelsError> {
        self.validate_layer_norm(LAYER_NORM_ROWS_FORMAT)
    }

    fn validate_layer_norm(
        &self,
        LayerNormInputFormat {
            input_element_bytes,
            input_rows_argument,
            weight_argument,
            bias_argument,
            output_rows_argument,
        }: LayerNormInputFormat,
    ) -> Result<(), NormalizationKernelsError> {
        let &Self {
            input_rows,
            weight,
            bias,
            row_count,
            column_count,
            output_rows,
            ..
        } = self;
        let row_dimensions = [row_count.get(), column_count.get()];
        let column_byte_count = checked_region_byte_count(&[column_count.get()], size_of::<f32>());

        [
            BufferArgumentRequiredBytes {
                argument: input_rows_argument,
                allocation: input_rows,
                required_byte_count: checked_region_byte_count(
                    &row_dimensions,
                    input_element_bytes,
                ),
            },
            BufferArgumentRequiredBytes {
                argument: weight_argument,
                allocation: weight,
                required_byte_count: column_byte_count,
            },
            BufferArgumentRequiredBytes {
                argument: bias_argument,
                allocation: bias,
                required_byte_count: column_byte_count,
            },
            BufferArgumentRequiredBytes {
                argument: output_rows_argument,
                allocation: output_rows,
                required_byte_count: checked_region_byte_count(&row_dimensions, size_of::<f32>()),
            },
        ]
        .into_iter()
        .try_for_each(BufferArgumentRequiredBytes::ensure_satisfied)
        .map_err(NormalizationKernelsError::BufferArgumentRejected)
    }
}

impl<TCount> WithoutBuffers for LayerNormRows<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            input_rows: self.input_rows.without_buffers(),
            weight: self.weight.without_buffers(),
            bias: self.bias.without_buffers(),
            output_rows: self.output_rows.without_buffers(),
            ..self
        }
    }
}
