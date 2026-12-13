use std::ffi::c_uint;
use std::num::NonZeroU32;

use mist_cuda_cubin_kernel_launcher::fixed_launch_shape::FixedLaunchShape;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_driver_api::cuda_tensor_map::CudaTensorMap;
use mist_cuda_driver_api::cuda_tensor_map_swizzle::CudaTensorMapSwizzle;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;
use mist_cuda_projection_tile_shapes::constants::PROJECTION_TILE;
use mist_cuda_projection_tile_shapes::mma_operand_start_alignment::MmaOperandStartAlignment;
use mist_cuda_projection_tile_shapes::mma_row_grid_tile::MmaRowGridTile;
use mist_cuda_projection_tile_shapes::projection_grid::ProjectionGrid;
use mist_cuda_quantized_activation_row_formats::nvfp4_activation_rows_and_block_scales::Nvfp4ActivationRowsAndBlockScales;
use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;

use crate::constants::MMA_TALL_TILES_MAX_CALL_ROWS;
use crate::constants::TENSOR_MAP_ROW_STRIDE_ALIGNMENT_BYTES;
use crate::dense_projection_buffer_argument::DenseProjectionBufferArgument;
use crate::dense_projection_kernel::DenseProjectionKernel;
use crate::dense_projection_kernels_error::DenseProjectionKernelsError;
use crate::nvfp4_linear_tensor_maps::Nvfp4LinearTensorMaps;
use crate::nvfp4_operand_tensor_maps::Nvfp4OperandTensorMaps;
use crate::nvfp4_weight::Nvfp4Weight;
use crate::projection_launch_shape::ProjectionLaunchShape;
use crate::tensor_map_box::TensorMapBox;
use crate::tensor_map_global_rows::TensorMapGlobalRows;
use crate::tensor_map_layout::TensorMapLayout;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Nvfp4LinearRows {
    pub input_rows: Nvfp4ActivationRowsAndBlockScales,
    pub weight: Nvfp4Weight,
    pub accumulator_scales: CudaDeviceRegion,
    pub output_columns_per_accumulator_scale: NonZeroU32,
    pub row_count: NonZeroU32,
    pub input_row_bytes: Nvfp4RowBytes,
    pub output_column_count: NonZeroU32,
    pub output_rows: CudaDeviceRegion,
}

impl Nvfp4LinearRows {
    pub(crate) const fn fixed_launch_shape(&self) -> FixedLaunchShape {
        ProjectionLaunchShape::chain_segment_fixed_launch_shape(self.output_column_count)
    }

    pub(crate) const fn planned_launch(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> PlannedKernelLaunch<DenseProjectionKernel> {
        self.planned_launch_for_kernels(
            fixed_shape,
            [
                DenseProjectionKernel::Nvfp4LinearMmaShortTiles,
                DenseProjectionKernel::Nvfp4LinearMmaTallTiles,
                DenseProjectionKernel::Nvfp4LinearMmaRowGridTilesStagedByTma,
                DenseProjectionKernel::Nvfp4LinearMmaRowGridTiles,
            ],
        )
    }

    pub(crate) const fn planned_logit_launch(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> PlannedKernelLaunch<DenseProjectionKernel> {
        self.planned_launch_for_kernels(
            fixed_shape,
            [
                DenseProjectionKernel::Nvfp4LogitMmaShortTiles,
                DenseProjectionKernel::Nvfp4LogitMmaTallTiles,
                DenseProjectionKernel::Nvfp4LogitMmaRowGridTilesStagedByTma,
                DenseProjectionKernel::Nvfp4LogitMmaRowGridTiles,
            ],
        )
    }

    pub(crate) fn tensor_maps(
        &self,
        mut found_or_encoded_tensor_map: impl FnMut(
            TensorMapLayout,
        ) -> Result<
            CudaTensorMap,
            DenseProjectionKernelsError,
        >,
    ) -> Result<Nvfp4LinearTensorMaps, DenseProjectionKernelsError> {
        let &Self {
            input_rows:
                Nvfp4ActivationRowsAndBlockScales {
                    packed_code_rows,
                    block_scale_rows: input_block_scale_rows,
                },
            weight:
                Nvfp4Weight {
                    packed_rows,
                    block_scale_rows,
                },
            input_row_bytes,
            ..
        } = self;
        let MmaRowGridTile { rows, columns, .. } =
            PROJECTION_TILE.mma_large_row_grid_tile_staged_by_tma;
        let chunk_row_bytes = PROJECTION_TILE.mma_row_grid_chunk_input_column_bytes;
        let chunk_row_block_scale_bytes = chunk_row_bytes
            .saturating_mul(Nvfp4RowBytes::elements_per_packed_byte().get())
            / Nvfp4RowBytes::block_element_count();
        let packed_codes_of = |region: CudaDeviceRegion, tile_rows: c_uint| TensorMapLayout {
            global: TensorMapGlobalRows {
                region,
                row_bytes: input_row_bytes.packed_byte_count(),
            },
            copied_box: TensorMapBox {
                row_bytes: chunk_row_bytes,
                rows: tile_rows,
                swizzle: CudaTensorMapSwizzle::Bytes128,
            },
        };
        let block_scales_of = |region: CudaDeviceRegion, tile_rows: c_uint| TensorMapLayout {
            global: TensorMapGlobalRows {
                region,
                row_bytes: input_row_bytes.block_scale_byte_count(),
            },
            copied_box: TensorMapBox {
                row_bytes: chunk_row_block_scale_bytes,
                rows: tile_rows,
                swizzle: CudaTensorMapSwizzle::Unswizzled,
            },
        };

        found_or_encoded_tensor_map(packed_codes_of(packed_code_rows, rows)).and_then(
            |input_packed_codes| {
                found_or_encoded_tensor_map(block_scales_of(input_block_scale_rows, rows)).and_then(
                    |input_block_scales| {
                        found_or_encoded_tensor_map(packed_codes_of(packed_rows, columns)).and_then(
                            |weight_packed_codes| {
                                found_or_encoded_tensor_map(block_scales_of(
                                    block_scale_rows,
                                    columns,
                                ))
                                .map(|weight_block_scales| {
                                    Nvfp4LinearTensorMaps {
                                        input: Nvfp4OperandTensorMaps {
                                            packed_codes: input_packed_codes,
                                            block_scales: input_block_scales,
                                        },
                                        weight: Nvfp4OperandTensorMaps {
                                            packed_codes: weight_packed_codes,
                                            block_scales: weight_block_scales,
                                        },
                                    }
                                })
                            },
                        )
                    },
                )
            },
        )
    }

    pub(crate) fn validate(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> Result<(), DenseProjectionKernelsError> {
        self.validate_for_output(
            fixed_shape,
            self.planned_launch(fixed_shape).kernel,
            size_of::<u16>(),
        )
    }

    pub(crate) fn validate_logits(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> Result<(), DenseProjectionKernelsError> {
        self.validate_for_output(
            fixed_shape,
            self.planned_logit_launch(fixed_shape).kernel,
            size_of::<f32>(),
        )
    }

    fn buffer_requirements(
        &self,
        output_element_bytes: usize,
    ) -> [BufferArgumentRequiredBytes<DenseProjectionBufferArgument>; 6] {
        let &Self {
            input_rows:
                Nvfp4ActivationRowsAndBlockScales {
                    packed_code_rows,
                    block_scale_rows: input_block_scale_rows,
                },
            weight:
                Nvfp4Weight {
                    packed_rows,
                    block_scale_rows,
                },
            accumulator_scales,
            output_columns_per_accumulator_scale,
            row_count,
            input_row_bytes,
            output_column_count,
            output_rows,
        } = self;
        let packed_byte_count = input_row_bytes.packed_byte_count();
        let block_scale_byte_count = input_row_bytes.block_scale_byte_count();

        [
            BufferArgumentRequiredBytes {
                argument: DenseProjectionBufferArgument::Nvfp4LinearRowsPackedInputRows,
                allocation: packed_code_rows,
                required_byte_count: checked_region_byte_count(
                    &[row_count.get(), packed_byte_count.get()],
                    size_of::<u8>(),
                ),
            },
            BufferArgumentRequiredBytes {
                argument: DenseProjectionBufferArgument::Nvfp4LinearRowsInputBlockScaleRows,
                allocation: input_block_scale_rows,
                required_byte_count: checked_region_byte_count(
                    &[row_count.get(), block_scale_byte_count.get()],
                    size_of::<u8>(),
                ),
            },
            BufferArgumentRequiredBytes {
                argument: DenseProjectionBufferArgument::Nvfp4LinearRowsPackedWeightRows,
                allocation: packed_rows,
                required_byte_count: checked_region_byte_count(
                    &[output_column_count.get(), packed_byte_count.get()],
                    size_of::<u8>(),
                ),
            },
            BufferArgumentRequiredBytes {
                argument: DenseProjectionBufferArgument::Nvfp4LinearRowsBlockScaleRows,
                allocation: block_scale_rows,
                required_byte_count: checked_region_byte_count(
                    &[output_column_count.get(), block_scale_byte_count.get()],
                    size_of::<u8>(),
                ),
            },
            BufferArgumentRequiredBytes {
                argument: DenseProjectionBufferArgument::Nvfp4LinearRowsAccumulatorScales,
                allocation: accumulator_scales,
                required_byte_count: checked_region_byte_count(
                    &[output_column_count
                        .get()
                        .div_ceil(output_columns_per_accumulator_scale.get())],
                    size_of::<f32>(),
                ),
            },
            BufferArgumentRequiredBytes {
                argument: DenseProjectionBufferArgument::Nvfp4LinearRowsOutputRows,
                allocation: output_rows,
                required_byte_count: checked_region_byte_count(
                    &[row_count.get(), output_column_count.get()],
                    output_element_bytes,
                ),
            },
        ]
    }

    const fn operand_rows_admit_tensor_maps(&self) -> bool {
        self.input_row_bytes
            .packed_byte_count()
            .get()
            .is_multiple_of(TENSOR_MAP_ROW_STRIDE_ALIGNMENT_BYTES.get())
            && self
                .input_row_bytes
                .block_scale_byte_count()
                .get()
                .is_multiple_of(TENSOR_MAP_ROW_STRIDE_ALIGNMENT_BYTES.get())
    }

    const fn planned_launch_for_kernels(
        &self,
        fixed_shape: FixedLaunchShape,
        [
            short_kernel,
            tall_kernel,
            row_grid_tma_kernel,
            row_grid_kernel,
        ]: [DenseProjectionKernel; 4],
    ) -> PlannedKernelLaunch<DenseProjectionKernel> {
        if self.row_count.get() <= PROJECTION_TILE.mma_short_tile_rows {
            fixed_shape.planned_launch(short_kernel, 1)
        } else if self.row_count.get() <= MMA_TALL_TILES_MAX_CALL_ROWS {
            fixed_shape.planned_launch(
                tall_kernel,
                self.row_count
                    .get()
                    .div_ceil(PROJECTION_TILE.mma_tall_tile_rows),
            )
        } else if self.operand_rows_admit_tensor_maps() {
            PROJECTION_TILE
                .mma_large_row_grid_tile_staged_by_tma
                .planned_launch(
                    row_grid_tma_kernel,
                    self.row_count,
                    self.output_column_count,
                )
        } else {
            PROJECTION_TILE.mma_large_row_grid_tile.planned_launch(
                row_grid_kernel,
                self.row_count,
                self.output_column_count,
            )
        }
    }

    fn validate_for_output(
        &self,
        fixed_shape: FixedLaunchShape,
        kernel: DenseProjectionKernel,
        output_element_bytes: usize,
    ) -> Result<(), DenseProjectionKernelsError> {
        PROJECTION_TILE
            .ensure_nvfp4_mma_input_columns_whole_k_groups(kernel, self.input_row_bytes)
            .map_err(DenseProjectionKernelsError::LaunchOutsideTileShapes)
            .and_then(|()| {
                ProjectionGrid {
                    kernel,
                    fixed_shape,
                }
                .ensure_within_grid_limit()
                .map_err(DenseProjectionKernelsError::LaunchOutsideTileShapes)
            })
            .and_then(|()| {
                MmaOperandStartAlignment {
                    kernel,
                    operands: [
                        self.input_rows.packed_code_rows,
                        self.input_rows.block_scale_rows,
                        self.weight.packed_rows,
                        self.weight.block_scale_rows,
                    ],
                }
                .ensure_starts_on_sixteen_byte_boundaries()
                .map_err(DenseProjectionKernelsError::LaunchOutsideTileShapes)
            })
            .and_then(|()| {
                self.buffer_requirements(output_element_bytes)
                    .into_iter()
                    .try_for_each(BufferArgumentRequiredBytes::ensure_satisfied)
                    .map_err(DenseProjectionKernelsError::BufferArgumentRejected)
            })
    }
}
