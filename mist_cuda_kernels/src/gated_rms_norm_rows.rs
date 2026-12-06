use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::buffer_requirement::BufferRequirement;
use crate::count_expression::CountExpression;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::kernel_buffer_argument::KernelBufferArgument;
use crate::without_buffers::WithoutBuffers;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GatedRmsNormRows<TCount = NonZeroU32> {
    pub input_rows: CudaDeviceRegion,
    pub gate_rows: CudaDeviceRegion,
    pub scale: CudaDeviceRegion,
    pub epsilon: f64,
    pub row_count: TCount,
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
            row_count,
            column_count,
            output_rows,
        } = self;

        GatedRmsNormRows {
            input_rows,
            gate_rows,
            scale,
            epsilon,
            row_count: row_count.resolve(counts),
            column_count,
            output_rows,
        }
    }
}

impl GatedRmsNormRows {
    pub(crate) fn validate(&self) -> Result<(), CudaKernelsError> {
        let &Self {
            input_rows,
            gate_rows,
            scale,
            row_count,
            column_count,
            output_rows,
            ..
        } = self;

        let [row_count, column_count] = [row_count.get(), column_count.get()];
        let rows_byte_count =
            checked_region_byte_count(&[row_count, column_count], size_of::<u16>());

        [
            BufferRequirement {
                argument: KernelBufferArgument::GatedRmsNormRowsInputRows,
                allocation: input_rows,
                required_byte_count: rows_byte_count,
            },
            BufferRequirement {
                argument: KernelBufferArgument::GatedRmsNormRowsGateRows,
                allocation: gate_rows,
                required_byte_count: rows_byte_count,
            },
            BufferRequirement {
                argument: KernelBufferArgument::GatedRmsNormRowsOutputRows,
                allocation: output_rows,
                required_byte_count: rows_byte_count,
            },
            BufferRequirement {
                argument: KernelBufferArgument::GatedRmsNormRowsScale,
                allocation: scale,
                required_byte_count: checked_region_byte_count(&[column_count], size_of::<f32>()),
            },
        ]
        .into_iter()
        .try_for_each(BufferRequirement::ensure_satisfied)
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
