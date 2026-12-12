use std::num::NonZeroU32;

use mist_cuda_cubin_kernel_launcher::fixed_launch_shape::FixedLaunchShape;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_cubin_kernel_launcher::row_tiling::RowTiling;
use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;
use mist_cuda_projection_tile_shapes::projection_grid::ProjectionGrid;

use crate::constants::LINEAR_STREAM_MIX_THREADS;
use crate::constants::LINEAR_STREAM_MIX_TILE_COLUMNS;
use crate::constants::LINEAR_STREAM_MIX_TILE_ROWS;
use crate::dense_projection_buffer_argument::DenseProjectionBufferArgument;
use crate::dense_projection_kernel::DenseProjectionKernel;
use crate::dense_projection_kernels_error::DenseProjectionKernelsError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LinearStreamMixRows {
    pub input_rows: CudaDeviceRegion,
    pub weight: CudaDeviceRegion,
    pub normed_streams: CudaDeviceRegion,
    pub stream_count: NonZeroU32,
    pub hidden_size: NonZeroU32,
    pub low_rank: NonZeroU32,
    pub row_count: NonZeroU32,
    pub output_rows: CudaDeviceRegion,
}

impl LinearStreamMixRows {
    pub(crate) const fn fixed_launch_shape(&self) -> FixedLaunchShape {
        FixedLaunchShape {
            block_count_y: self
                .hidden_size
                .get()
                .div_ceil(LINEAR_STREAM_MIX_TILE_COLUMNS),
            threads_per_block: LINEAR_STREAM_MIX_THREADS,
            row_tiling: RowTiling::Unavailable,
        }
    }

    pub(crate) const fn planned_launch(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> PlannedKernelLaunch<DenseProjectionKernel> {
        fixed_shape.planned_launch(
            DenseProjectionKernel::LinearStreamMixMmaTiles,
            self.row_count.get().div_ceil(LINEAR_STREAM_MIX_TILE_ROWS),
        )
    }

    pub(crate) fn validate(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> Result<(), DenseProjectionKernelsError> {
        let &Self {
            input_rows,
            weight,
            normed_streams,
            stream_count,
            hidden_size,
            low_rank,
            row_count,
            output_rows,
        } = self;

        ProjectionGrid {
            kernel: DenseProjectionKernel::LinearStreamMixMmaTiles,
            fixed_shape,
        }
        .ensure_within_grid_limit()
        .map_err(DenseProjectionKernelsError::LaunchOutsideTileShapes)
        .and_then(|()| {
            [
                BufferArgumentRequiredBytes {
                    argument: DenseProjectionBufferArgument::LinearStreamMixRowsInputRows,
                    allocation: input_rows,
                    required_byte_count: checked_region_byte_count(
                        &[row_count.get(), low_rank.get()],
                        size_of::<u16>(),
                    ),
                },
                BufferArgumentRequiredBytes {
                    argument: DenseProjectionBufferArgument::LinearStreamMixRowsWeight,
                    allocation: weight,
                    required_byte_count: checked_region_byte_count(
                        &[stream_count.get(), hidden_size.get(), low_rank.get()],
                        size_of::<u16>(),
                    ),
                },
                BufferArgumentRequiredBytes {
                    argument: DenseProjectionBufferArgument::LinearStreamMixRowsNormedStreams,
                    allocation: normed_streams,
                    required_byte_count: checked_region_byte_count(
                        &[row_count.get(), stream_count.get(), hidden_size.get()],
                        size_of::<u16>(),
                    ),
                },
                BufferArgumentRequiredBytes {
                    argument: DenseProjectionBufferArgument::LinearStreamMixRowsOutputRows,
                    allocation: output_rows,
                    required_byte_count: checked_region_byte_count(
                        &[row_count.get(), hidden_size.get()],
                        size_of::<u16>(),
                    ),
                },
            ]
            .into_iter()
            .try_for_each(BufferArgumentRequiredBytes::ensure_satisfied)
            .map_err(DenseProjectionKernelsError::BufferArgumentRejected)
        })
    }
}
