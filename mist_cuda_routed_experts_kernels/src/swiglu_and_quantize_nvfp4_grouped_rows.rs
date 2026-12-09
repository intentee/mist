use std::iter;
use std::num::NonZeroU32;

use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_cuda_cubin_kernel_launcher::constants::THREADS_PER_WARP;
use mist_cuda_cubin_kernel_launcher::constants::WARP_SCHEDULERS_PER_MULTIPROCESSOR;
use mist_cuda_cubin_kernel_launcher::fixed_launch_shape::FixedLaunchShape;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_cubin_kernel_launcher::row_tiling::RowTiling;
use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;
use mist_cuda_kernel_buffer_argument_checks::buffer_start_sixteen_byte_alignment_check::BufferStartSixteenByteAlignmentCheck;
use mist_cuda_kernel_buffer_argument_checks::token_row_columns::TokenRowColumns;
use mist_cuda_quantized_activation_row_formats::nvfp4_activation_rows_and_block_scales::Nvfp4ActivationRowsAndBlockScales;
use mist_cuda_quantized_activation_row_formats::nvfp4_row_blocks::Nvfp4RowBlocks;
use mist_nvfp4_activation_quantization::nvfp4_input_global_scale::Nvfp4InputGlobalScale;
use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;

use crate::constants::NVFP4_EXPERT_TILE;
use crate::expert_routing::ExpertRouting;
use crate::expert_tiles::ExpertTiles;
use crate::routed_experts_buffer_argument::RoutedExpertsBufferArgument;
use crate::routed_experts_kernel::RoutedExpertsKernel;
use crate::routed_experts_kernels_error::RoutedExpertsKernelsError;

const fn thread_per_expert_tile_nvfp4_block_fixed_launch_shape(
    row_bytes: Nvfp4RowBytes,
) -> FixedLaunchShape {
    let block_scale_byte_count = row_bytes.block_scale_byte_count();
    let threads_per_block = WARP_SCHEDULERS_PER_MULTIPROCESSOR.saturating_mul(THREADS_PER_WARP);

    FixedLaunchShape {
        block_count_y: NVFP4_EXPERT_TILE
            .rows
            .saturating_mul(block_scale_byte_count.get())
            .div_ceil(threads_per_block),
        threads_per_block,
        row_tiling: RowTiling::Unavailable,
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SwigluAndQuantizeNvfp4GroupedRows<TCount = NonZeroU32> {
    pub gate: TokenRowColumns,
    pub up: TokenRowColumns,
    pub row_bytes: Nvfp4RowBytes,
    pub expert_down_input_global_scales: CudaDeviceRegion,
    pub routing: ExpertRouting,
    pub expert_tiles: ExpertTiles,
    pub assignment_count: TCount,
    pub quantized_rows: Nvfp4ActivationRowsAndBlockScales,
}

impl<TCount: CountExpression> SwigluAndQuantizeNvfp4GroupedRows<TCount> {
    #[must_use]
    pub fn resolve(self, counts: &TCount::RoundCounts) -> SwigluAndQuantizeNvfp4GroupedRows {
        let Self {
            gate,
            up,
            row_bytes,
            expert_down_input_global_scales,
            routing,
            expert_tiles,
            assignment_count,
            quantized_rows,
        } = self;

        SwigluAndQuantizeNvfp4GroupedRows {
            gate,
            up,
            row_bytes,
            expert_down_input_global_scales,
            routing,
            expert_tiles,
            assignment_count: assignment_count.resolve(counts),
            quantized_rows,
        }
    }
}

impl SwigluAndQuantizeNvfp4GroupedRows {
    pub(crate) const fn fixed_launch_shape(&self) -> FixedLaunchShape {
        thread_per_expert_tile_nvfp4_block_fixed_launch_shape(self.row_bytes)
    }

    pub(crate) const fn planned_launch(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> PlannedKernelLaunch<RoutedExpertsKernel> {
        fixed_shape.planned_launch(
            RoutedExpertsKernel::SwigluAndQuantizeNvfp4GroupedRows,
            self.routing.max_tile_count(self.assignment_count),
        )
    }

    pub(crate) fn validate(&self) -> Result<(), RoutedExpertsKernelsError> {
        let &Self {
            gate,
            up,
            row_bytes,
            expert_down_input_global_scales,
            routing,
            expert_tiles,
            assignment_count,
            quantized_rows,
        } = self;

        routing
            .validate()
            .and_then(|()| Nvfp4RowBlocks::of_rows(assignment_count, row_bytes).map_err(RoutedExpertsKernelsError::QuantizedActivationRowsRejected))
            .and_then(|blocks| self.ensure_vector_loads().map(|()| blocks))
            .and_then(|blocks| {
                gate.ensure_holds(
                    RoutedExpertsBufferArgument::SwigluAndQuantizeNvfp4GroupedRowsGateRows,
                    assignment_count,
                    u64::from(row_bytes.columns().get()),
                    size_of::<u16>(),
                )
.map_err(RoutedExpertsKernelsError::BufferArgumentRejected)
                .and_then(|()| {
                    up.ensure_holds(
                        RoutedExpertsBufferArgument::SwigluAndQuantizeNvfp4GroupedRowsUpRows,
                        assignment_count,
                        u64::from(row_bytes.columns().get()),
                        size_of::<u16>(),
                    )
.map_err(RoutedExpertsKernelsError::BufferArgumentRejected)
                })
                .and_then(|()| {
                    blocks.ensure_held_by(
                        quantized_rows,
                        [
                            RoutedExpertsBufferArgument::SwigluAndQuantizeNvfp4GroupedRowsPackedCodeRows,
                            RoutedExpertsBufferArgument::SwigluAndQuantizeNvfp4GroupedRowsBlockScaleRows,
                        ],
                    )
.map_err(RoutedExpertsKernelsError::QuantizedActivationRowsRejected)
                })
            })
            .and_then(|()| {
                iter::once(BufferArgumentRequiredBytes {
                    argument:
                        RoutedExpertsBufferArgument::SwigluAndQuantizeNvfp4GroupedRowsExpertDownInputGlobalScales,
                    allocation: expert_down_input_global_scales,
                    required_byte_count: checked_region_byte_count(
                        &[routing.expert_count.get()],
                        size_of::<Nvfp4InputGlobalScale>(),
                    ),
                })
                .chain(expert_tiles.requirements(
                    routing.max_tile_count(assignment_count),
                    [
                        RoutedExpertsBufferArgument::SwigluAndQuantizeNvfp4GroupedRowsTileExperts,
                        RoutedExpertsBufferArgument::SwigluAndQuantizeNvfp4GroupedRowsTileFirstRows,
                        RoutedExpertsBufferArgument::SwigluAndQuantizeNvfp4GroupedRowsTileRowCounts,
                        RoutedExpertsBufferArgument::SwigluAndQuantizeNvfp4GroupedRowsTileCount,
                    ],
                ))
                .try_for_each(BufferArgumentRequiredBytes::ensure_satisfied)
.map_err(RoutedExpertsKernelsError::BufferArgumentRejected)
            })
    }

    fn ensure_vector_loads(&self) -> Result<(), RoutedExpertsKernelsError> {
        let &Self {
            gate,
            up,
            quantized_rows,
            ..
        } = self;

        gate.admits_sixteen_byte_access(size_of::<u16>())
            .then_some(())
            .ok_or(
                RoutedExpertsKernelsError::SwigluAndQuantizeNvfp4GroupedRowsArgumentNotVectorAligned {
                    argument: RoutedExpertsBufferArgument::SwigluAndQuantizeNvfp4GroupedRowsGateRows,
                },
            )
            .and_then(|()| {
                up.admits_sixteen_byte_access(size_of::<u16>())
                    .then_some(())
                    .ok_or(
                    RoutedExpertsKernelsError::SwigluAndQuantizeNvfp4GroupedRowsArgumentNotVectorAligned {
                        argument: RoutedExpertsBufferArgument::SwigluAndQuantizeNvfp4GroupedRowsUpRows,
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
                    RoutedExpertsKernelsError::SwigluAndQuantizeNvfp4GroupedRowsArgumentNotVectorAligned {
                        argument:
                            RoutedExpertsBufferArgument::SwigluAndQuantizeNvfp4GroupedRowsPackedCodeRows,
                    },
                )
            })
    }
}

impl<TCount> WithoutBuffers for SwigluAndQuantizeNvfp4GroupedRows<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            gate: self.gate.without_buffers(),
            up: self.up.without_buffers(),
            expert_down_input_global_scales: self.expert_down_input_global_scales.without_buffers(),
            expert_tiles: self.expert_tiles.without_buffers(),
            quantized_rows: self.quantized_rows.without_buffers(),
            ..self
        }
    }
}
