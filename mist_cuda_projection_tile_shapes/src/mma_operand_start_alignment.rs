use std::fmt::Debug;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_start_sixteen_byte_alignment_check::BufferStartSixteenByteAlignmentCheck;

use crate::projection_tile_shapes_error::ProjectionTileShapesError;

#[derive(Clone, Copy, Debug)]
pub struct MmaOperandStartAlignment<TKernel, const OPERAND_COUNT: usize> {
    pub kernel: TKernel,
    pub operands: [CudaDeviceRegion; OPERAND_COUNT],
}

impl<TKernel: Debug, const OPERAND_COUNT: usize> MmaOperandStartAlignment<TKernel, OPERAND_COUNT> {
    /// # Errors
    ///
    /// Returns [`ProjectionTileShapesError::MmaOperandsNotOnSixteenByteBoundaries`] when an operand does not start on a 16-byte boundary.
    pub fn ensure_starts_on_sixteen_byte_boundaries(
        self,
    ) -> Result<(), ProjectionTileShapesError<TKernel>> {
        let Self { kernel, operands } = self;

        operands
            .into_iter()
            .all(|buffer| {
                BufferStartSixteenByteAlignmentCheck { buffer }.starts_on_sixteen_byte_boundary()
            })
            .then_some(())
            .ok_or(ProjectionTileShapesError::MmaOperandsNotOnSixteenByteBoundaries { kernel })
    }
}
