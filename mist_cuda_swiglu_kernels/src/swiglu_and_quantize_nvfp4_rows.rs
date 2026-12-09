use std::num::NonZeroU32;

use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_cuda_cubin_kernel_launcher::fixed_launch_shape::FixedLaunchShape;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;
use mist_cuda_kernel_buffer_argument_checks::buffer_start_sixteen_byte_alignment_check::BufferStartSixteenByteAlignmentCheck;
use mist_cuda_kernel_buffer_argument_checks::token_row_columns::TokenRowColumns;
use mist_cuda_quantized_activation_row_formats::nvfp4_activation_rows_and_block_scales::Nvfp4ActivationRowsAndBlockScales;
use mist_cuda_quantized_activation_row_formats::nvfp4_row_blocks::Nvfp4RowBlocks;
use mist_nvfp4_activation_quantization::nvfp4_input_global_scale::Nvfp4InputGlobalScale;
use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;

use crate::swiglu_buffer_argument::SwigluBufferArgument;
use crate::swiglu_kernel::SwigluKernel;
use crate::swiglu_kernels_error::SwigluKernelsError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SwigluAndQuantizeNvfp4Rows<TCount = NonZeroU32> {
    pub gate: TokenRowColumns,
    pub up: TokenRowColumns,
    pub token_count: TCount,
    pub row_bytes: Nvfp4RowBytes,
    pub input_global_scale: CudaDeviceRegion,
    pub quantized_rows: Nvfp4ActivationRowsAndBlockScales,
}

impl<TCount: CountExpression> SwigluAndQuantizeNvfp4Rows<TCount> {
    #[must_use]
    pub fn resolve(self, counts: &TCount::RoundCounts) -> SwigluAndQuantizeNvfp4Rows {
        let Self {
            gate,
            up,
            token_count,
            row_bytes,
            input_global_scale,
            quantized_rows,
        } = self;

        SwigluAndQuantizeNvfp4Rows {
            gate,
            up,
            token_count: token_count.resolve(counts),
            row_bytes,
            input_global_scale,
            quantized_rows,
        }
    }
}

impl SwigluAndQuantizeNvfp4Rows {
    pub(crate) const fn planned_launch(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> PlannedKernelLaunch<SwigluKernel> {
        fixed_shape.planned_launch(
            SwigluKernel::SwigluAndQuantizeNvfp4Rows,
            self.token_count
                .get()
                .saturating_mul(self.row_bytes.block_scale_byte_count().get())
                .div_ceil(fixed_shape.threads_per_block),
        )
    }

    pub(crate) fn validate(&self) -> Result<(), SwigluKernelsError> {
        let &Self {
            gate,
            up,
            token_count,
            row_bytes,
            input_global_scale,
            quantized_rows,
        } = self;

        Nvfp4RowBlocks::of_rows(token_count, row_bytes)
            .map_err(SwigluKernelsError::QuantizedActivationRowsRejected)
            .and_then(|blocks| self.ensure_vector_loads().map(|()| blocks))
            .and_then(|blocks| {
                gate.ensure_holds(
                    SwigluBufferArgument::SwigluAndQuantizeNvfp4RowsGateRows,
                    token_count,
                    u64::from(row_bytes.columns().get()),
                    size_of::<u16>(),
                )
                .map_err(SwigluKernelsError::BufferArgumentRejected)
                .and_then(|()| {
                    up.ensure_holds(
                        SwigluBufferArgument::SwigluAndQuantizeNvfp4RowsUpRows,
                        token_count,
                        u64::from(row_bytes.columns().get()),
                        size_of::<u16>(),
                    )
                    .map_err(SwigluKernelsError::BufferArgumentRejected)
                })
                .and_then(|()| {
                    blocks
                        .ensure_held_by(
                            quantized_rows,
                            [
                                SwigluBufferArgument::SwigluAndQuantizeNvfp4RowsPackedCodeRows,
                                SwigluBufferArgument::SwigluAndQuantizeNvfp4RowsBlockScaleRows,
                            ],
                        )
                        .map_err(SwigluKernelsError::QuantizedActivationRowsRejected)
                })
            })
            .and_then(|()| {
                BufferArgumentRequiredBytes {
                    argument: SwigluBufferArgument::SwigluAndQuantizeNvfp4RowsInputGlobalScale,
                    allocation: input_global_scale,
                    required_byte_count: Some(size_of::<Nvfp4InputGlobalScale>()),
                }
                .ensure_satisfied()
                .map_err(SwigluKernelsError::BufferArgumentRejected)
            })
    }

    fn ensure_vector_loads(&self) -> Result<(), SwigluKernelsError> {
        let &Self {
            gate,
            up,
            quantized_rows,
            ..
        } = self;

        gate.admits_sixteen_byte_access(size_of::<u16>())
            .then_some(())
            .ok_or(
                SwigluKernelsError::SwigluAndQuantizeNvfp4RowsArgumentNotVectorAligned {
                    argument: SwigluBufferArgument::SwigluAndQuantizeNvfp4RowsGateRows,
                },
            )
            .and_then(|()| {
                up.admits_sixteen_byte_access(size_of::<u16>())
                    .then_some(())
                    .ok_or(
                        SwigluKernelsError::SwigluAndQuantizeNvfp4RowsArgumentNotVectorAligned {
                            argument: SwigluBufferArgument::SwigluAndQuantizeNvfp4RowsUpRows,
                        },
                    )
            })
            .and_then(|()| {
                BufferStartSixteenByteAlignmentCheck {
                    buffer: quantized_rows.packed_code_rows,
                }
                .starts_on_sixteen_byte_boundary()
                .then_some(())
                .ok_or(
                    SwigluKernelsError::SwigluAndQuantizeNvfp4RowsArgumentNotVectorAligned {
                        argument: SwigluBufferArgument::SwigluAndQuantizeNvfp4RowsPackedCodeRows,
                    },
                )
            })
    }
}

impl<TCount> WithoutBuffers for SwigluAndQuantizeNvfp4Rows<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            gate: self.gate.without_buffers(),
            up: self.up.without_buffers(),
            input_global_scale: self.input_global_scale.without_buffers(),
            quantized_rows: self.quantized_rows.without_buffers(),
            ..self
        }
    }
}
