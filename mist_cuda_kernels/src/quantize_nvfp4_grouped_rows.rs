use std::iter;
use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_nvfp4_token_quantization::nvfp4_input_global_scale::Nvfp4InputGlobalScale;

use crate::buffer_requirement::BufferRequirement;
use crate::count_expression::CountExpression;
use crate::cuda_kernel::CudaKernel;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::expert_routing::ExpertRouting;
use crate::expert_tiles::ExpertTiles;
use crate::fixed_launch_shape::FixedLaunchShape;
use crate::kernel_buffer_argument::KernelBufferArgument;
use crate::nvfp4_quantized_rows::Nvfp4QuantizedRows;
use crate::nvfp4_row_quantization::Nvfp4RowQuantization;
use crate::planned_kernel_launch::PlannedKernelLaunch;

#[derive(Clone, Copy, Debug)]
pub struct QuantizeNvfp4GroupedRows<TCount = NonZeroU32> {
    pub input_rows: CudaDeviceRegion,
    pub column_count: NonZeroU32,
    pub expert_input_global_scales: CudaDeviceRegion,
    pub routing: ExpertRouting,
    pub expert_tiles: ExpertTiles,
    pub assignment_count: TCount,
    pub quantized_rows: Nvfp4QuantizedRows,
}

impl<TCount: CountExpression> QuantizeNvfp4GroupedRows<TCount> {
    #[must_use]
    pub fn resolve(self, counts: TCount::Counts) -> QuantizeNvfp4GroupedRows {
        let Self {
            input_rows,
            column_count,
            expert_input_global_scales,
            routing,
            expert_tiles,
            assignment_count,
            quantized_rows,
        } = self;

        QuantizeNvfp4GroupedRows {
            input_rows,
            column_count,
            expert_input_global_scales,
            routing,
            expert_tiles,
            assignment_count: assignment_count.resolve(counts),
            quantized_rows,
        }
    }
}

impl QuantizeNvfp4GroupedRows {
    pub(crate) fn fixed_launch_shape(&self) -> FixedLaunchShape {
        FixedLaunchShape::thread_per_nvfp4_block_of_expert_tile(self.column_count)
    }

    pub(crate) const fn planned_launch(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> PlannedKernelLaunch {
        fixed_shape.planned_launch(
            CudaKernel::QuantizeNvfp4GroupedRows,
            self.routing.max_tile_count(self.assignment_count),
        )
    }

    pub(crate) fn validate(&self) -> Result<(), CudaKernelsError> {
        let &Self {
            input_rows,
            column_count,
            expert_input_global_scales,
            routing,
            expert_tiles,
            assignment_count,
            quantized_rows,
        } = self;

        routing.validate().and_then(|()| {
            Nvfp4RowQuantization {
                input_rows,
                row_count: assignment_count,
                column_count,
                quantized_rows,
            }
            .validate([
                KernelBufferArgument::QuantizeNvfp4GroupedRowsInputRows,
                KernelBufferArgument::QuantizeNvfp4GroupedRowsPackedCodeRows,
                KernelBufferArgument::QuantizeNvfp4GroupedRowsBlockScaleRows,
            ])
            .and_then(|()| {
                iter::once(BufferRequirement {
                    argument: KernelBufferArgument::QuantizeNvfp4GroupedRowsExpertInputGlobalScales,
                    allocation: expert_input_global_scales,
                    required_byte_count: checked_region_byte_count(
                        &[routing.expert_count.get()],
                        size_of::<Nvfp4InputGlobalScale>(),
                    ),
                })
                .chain(expert_tiles.requirements(
                    routing.max_tile_count(assignment_count),
                    [
                        KernelBufferArgument::QuantizeNvfp4GroupedRowsTileExperts,
                        KernelBufferArgument::QuantizeNvfp4GroupedRowsTileFirstRows,
                        KernelBufferArgument::QuantizeNvfp4GroupedRowsTileRowCounts,
                        KernelBufferArgument::QuantizeNvfp4GroupedRowsTileCount,
                    ],
                ))
                .try_for_each(BufferRequirement::ensure_satisfied)
            })
        })
    }
}
