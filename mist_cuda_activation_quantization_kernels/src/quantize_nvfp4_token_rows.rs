use std::num::NonZeroU32;

use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_cuda_cubin_kernel_launcher::fixed_launch_shape::FixedLaunchShape;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;
use mist_cuda_quantized_activation_row_formats::nvfp4_activation_rows_and_block_scales::Nvfp4ActivationRowsAndBlockScales;
use mist_cuda_quantized_activation_row_formats::nvfp4_row_quantization::Nvfp4RowQuantization;
use mist_nvfp4_activation_quantization::nvfp4_input_global_scale::Nvfp4InputGlobalScale;
use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;

use crate::activation_quantization_buffer_argument::ActivationQuantizationBufferArgument;
use crate::activation_quantization_kernel::ActivationQuantizationKernel;
use crate::activation_quantization_kernels_error::ActivationQuantizationKernelsError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct QuantizeNvfp4TokenRows<TCount = NonZeroU32> {
    pub input_rows: CudaDeviceRegion,
    pub token_count: TCount,
    pub row_bytes: Nvfp4RowBytes,
    pub input_global_scale: CudaDeviceRegion,
    pub quantized_rows: Nvfp4ActivationRowsAndBlockScales,
}

impl<TCount: CountExpression> QuantizeNvfp4TokenRows<TCount> {
    #[must_use]
    pub fn resolve(self, counts: &TCount::RoundCounts) -> QuantizeNvfp4TokenRows {
        let Self {
            input_rows,
            token_count,
            row_bytes,
            input_global_scale,
            quantized_rows,
        } = self;

        QuantizeNvfp4TokenRows {
            input_rows,
            token_count: token_count.resolve(counts),
            row_bytes,
            input_global_scale,
            quantized_rows,
        }
    }
}

impl QuantizeNvfp4TokenRows {
    pub(crate) const fn planned_launch(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> PlannedKernelLaunch<ActivationQuantizationKernel> {
        fixed_shape.planned_launch(
            ActivationQuantizationKernel::QuantizeNvfp4TokenRows,
            self.token_count
                .get()
                .saturating_mul(self.row_bytes.block_scale_byte_count().get())
                .div_ceil(fixed_shape.threads_per_block),
        )
    }

    pub(crate) fn validate(&self) -> Result<(), ActivationQuantizationKernelsError> {
        let &Self {
            input_rows,
            token_count,
            row_bytes,
            input_global_scale,
            quantized_rows,
        } = self;

        Nvfp4RowQuantization {
            input_rows,
            row_count: token_count,
            row_bytes,
            quantized_rows,
        }
        .validate([
            ActivationQuantizationBufferArgument::QuantizeNvfp4TokenRowsInputRows,
            ActivationQuantizationBufferArgument::QuantizeNvfp4TokenRowsPackedCodeRows,
            ActivationQuantizationBufferArgument::QuantizeNvfp4TokenRowsBlockScaleRows,
        ])
        .map_err(ActivationQuantizationKernelsError::QuantizedActivationRowsRejected)
        .and_then(|()| {
            BufferArgumentRequiredBytes {
                argument:
                    ActivationQuantizationBufferArgument::QuantizeNvfp4TokenRowsInputGlobalScale,
                allocation: input_global_scale,
                required_byte_count: Some(size_of::<Nvfp4InputGlobalScale>()),
            }
            .ensure_satisfied()
            .map_err(ActivationQuantizationKernelsError::BufferArgumentRejected)
        })
    }
}

impl<TCount> WithoutBuffers for QuantizeNvfp4TokenRows<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            input_rows: self.input_rows.without_buffers(),
            input_global_scale: self.input_global_scale.without_buffers(),
            quantized_rows: self.quantized_rows.without_buffers(),
            ..self
        }
    }
}
