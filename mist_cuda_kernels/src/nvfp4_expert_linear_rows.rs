use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;

use crate::buffer_requirement::BufferRequirement;
use crate::constants::PROJECTION_TILE;
use crate::count_expression::CountExpression;
use crate::cuda_kernel::CudaKernel;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::expert_routing::ExpertRouting;
use crate::expert_tiles::ExpertTiles;
use crate::fixed_launch_shape::FixedLaunchShape;
use crate::kernel_buffer_argument::KernelBufferArgument;
use crate::nvfp4_expert_weights::Nvfp4ExpertWeights;

#[derive(Clone, Copy, Debug)]
pub struct Nvfp4ExpertLinearRows<TCount = NonZeroU32> {
    pub input_rows: CudaDeviceRegion,
    pub weights: Nvfp4ExpertWeights,
    pub routing: ExpertRouting,
    pub expert_tiles: ExpertTiles,
    pub assignment_count: TCount,
    pub input_column_count: NonZeroU32,
    pub output_column_count: NonZeroU32,
    pub output_rows: CudaDeviceRegion,
}

impl<TCount: CountExpression> Nvfp4ExpertLinearRows<TCount> {
    #[must_use]
    pub fn resolve(self, counts: TCount::Counts) -> Nvfp4ExpertLinearRows {
        let Self {
            input_rows,
            weights,
            routing,
            expert_tiles,
            assignment_count,
            input_column_count,
            output_column_count,
            output_rows,
        } = self;

        Nvfp4ExpertLinearRows {
            input_rows,
            weights,
            routing,
            expert_tiles,
            assignment_count: assignment_count.resolve(counts),
            input_column_count,
            output_column_count,
            output_rows,
        }
    }
}

impl Nvfp4ExpertLinearRows {
    pub(crate) fn validate(&self, fixed_shape: FixedLaunchShape) -> Result<(), CudaKernelsError> {
        let &Self {
            input_rows,
            weights:
                Nvfp4ExpertWeights {
                    packed_rows,
                    block_scale_rows,
                    global_scales,
                    output_columns_per_global_scale,
                },
            routing,
            expert_tiles,
            assignment_count,
            input_column_count,
            output_column_count,
            output_rows,
        } = self;
        let expert_weight_rows = routing
            .expert_count
            .get()
            .saturating_mul(output_column_count.get());

        routing
            .validate()
            .and_then(|()| fixed_shape.ensure_projection_grid(CudaKernel::Nvfp4ExpertLinearRows))
            .and_then(|()| self.row_tiled_row_bytes())
            .and_then(|row_bytes| self.ensure_whole_tile_global_scales().map(|()| row_bytes))
            .and_then(
                |Nvfp4RowBytes {
                     packed_byte_count,
                     block_scale_byte_count,
                 }| {
                    [
                        BufferRequirement {
                            argument: KernelBufferArgument::Nvfp4ExpertLinearRowsInputRows,
                            allocation: input_rows,
                            required_byte_count: checked_region_byte_count(
                                &[assignment_count.get(), input_column_count.get()],
                                size_of::<u16>(),
                            ),
                        },
                        BufferRequirement {
                            argument: KernelBufferArgument::Nvfp4ExpertLinearRowsPackedWeightRows,
                            allocation: packed_rows,
                            required_byte_count: checked_region_byte_count(
                                &[expert_weight_rows, packed_byte_count.get()],
                                size_of::<u8>(),
                            ),
                        },
                        BufferRequirement {
                            argument: KernelBufferArgument::Nvfp4ExpertLinearRowsBlockScaleRows,
                            allocation: block_scale_rows,
                            required_byte_count: checked_region_byte_count(
                                &[expert_weight_rows, block_scale_byte_count.get()],
                                size_of::<u8>(),
                            ),
                        },
                        BufferRequirement {
                            argument: KernelBufferArgument::Nvfp4ExpertLinearRowsGlobalScales,
                            allocation: global_scales,
                            required_byte_count: checked_region_byte_count(
                                &[
                                    routing.expert_count.get(),
                                    output_column_count.get() / output_columns_per_global_scale,
                                ],
                                size_of::<f32>(),
                            ),
                        },
                        BufferRequirement {
                            argument: KernelBufferArgument::Nvfp4ExpertLinearRowsOutputRows,
                            allocation: output_rows,
                            required_byte_count: checked_region_byte_count(
                                &[assignment_count.get(), output_column_count.get()],
                                size_of::<u16>(),
                            ),
                        },
                    ]
                    .into_iter()
                    .chain(expert_tiles.requirements(
                        routing.max_tile_count(assignment_count),
                        [
                            KernelBufferArgument::Nvfp4ExpertLinearRowsTileExperts,
                            KernelBufferArgument::Nvfp4ExpertLinearRowsTileFirstRows,
                            KernelBufferArgument::Nvfp4ExpertLinearRowsTileRowCounts,
                            KernelBufferArgument::Nvfp4ExpertLinearRowsTileCount,
                        ],
                    ))
                    .try_for_each(BufferRequirement::ensure_satisfied)
                },
            )
    }

    fn ensure_whole_tile_global_scales(&self) -> Result<(), CudaKernelsError> {
        let &Self {
            weights:
                Nvfp4ExpertWeights {
                    output_columns_per_global_scale,
                    ..
                },
            output_column_count,
            ..
        } = self;
        let [
            output_columns_per_global_scale,
            output_column_count,
            tile_column_count,
        ] = [
            output_columns_per_global_scale.get(),
            output_column_count.get(),
            PROJECTION_TILE.columns(),
        ];

        (output_column_count.is_multiple_of(output_columns_per_global_scale)
            && output_columns_per_global_scale.is_multiple_of(tile_column_count))
        .then_some(())
        .ok_or(
            CudaKernelsError::Nvfp4ExpertGlobalScaleColumnsNotWholeTiles {
                output_columns_per_global_scale,
                output_column_count,
                tile_column_count,
            },
        )
    }

    fn row_tiled_row_bytes(&self) -> Result<Nvfp4RowBytes, CudaKernelsError> {
        let &Self {
            input_rows,
            weights: Nvfp4ExpertWeights { packed_rows, .. },
            input_column_count,
            ..
        } = self;
        let not_row_tiled = CudaKernelsError::Nvfp4ExpertLinearRowsNotRowTiled {
            input_column_count: input_column_count.get(),
            chunk_input_columns: PROJECTION_TILE.chunk_input_columns,
        };

        Nvfp4RowBytes::of_input_columns(input_column_count)
            .filter(
                |Nvfp4RowBytes {
                     packed_byte_count, ..
                 }| {
                    input_column_count
                        .get()
                        .is_multiple_of(PROJECTION_TILE.chunk_input_columns)
                        && PROJECTION_TILE.admits_vector_loads(
                            input_rows,
                            input_column_count,
                            size_of::<u16>(),
                        )
                        && PROJECTION_TILE.admits_vector_loads(
                            packed_rows,
                            *packed_byte_count,
                            size_of::<u8>(),
                        )
                },
            )
            .ok_or(not_row_tiled)
    }
}
