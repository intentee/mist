use std::num::NonZeroU32;

use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_cuda_cubin_kernel_launcher::fixed_launch_shape::FixedLaunchShape;
use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;

use crate::dense_projection_buffer_argument::DenseProjectionBufferArgument;
use crate::dense_projection_kernels_error::DenseProjectionKernelsError;
use crate::linear_rows::LinearRows;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AffineRows<TCount = NonZeroU32> {
    pub projection: LinearRows<TCount>,
    pub bias: CudaDeviceRegion,
}

impl<TCount: CountExpression> AffineRows<TCount> {
    #[must_use]
    pub fn resolve(self, counts: &TCount::RoundCounts) -> AffineRows {
        let Self { projection, bias } = self;

        AffineRows {
            projection: projection.resolve(counts),
            bias,
        }
    }
}

impl AffineRows {
    pub(crate) fn validate(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> Result<(), DenseProjectionKernelsError> {
        let &Self { projection, bias } = self;

        projection.validate_affine_rows(fixed_shape).and_then(|()| {
            BufferArgumentRequiredBytes {
                argument: DenseProjectionBufferArgument::F32AffineRowsBias,
                allocation: bias,
                required_byte_count: checked_region_byte_count(
                    &[projection.output_column_count.get()],
                    size_of::<f32>(),
                ),
            }
            .ensure_satisfied()
            .map_err(DenseProjectionKernelsError::BufferArgumentRejected)
        })
    }
}

impl<TCount> WithoutBuffers for AffineRows<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            projection: self.projection.without_buffers(),
            bias: self.bias.without_buffers(),
        }
    }
}
