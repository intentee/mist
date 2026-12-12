use std::num::NonZeroU32;

use mist_cuda_cubin_kernel_launcher::grid_and_block_dimensions::GridAndBlockDimensions;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;
use mist_cuda_routed_experts_kernels::expert_routing::ExpertRouting;
use mist_cuda_routed_experts_kernels::expert_tiles::ExpertTiles;

use crate::constants::QWEN4_MOE_BF16_OUTPUT_COLUMNS_PER_BLOCK;
use crate::constants::QWEN4_MOE_BLOCK_THREADS;
use crate::qwen4_moe_buffer_argument::Qwen4MoeBufferArgument;
use crate::qwen4_moe_kernel::Qwen4MoeKernel;
use crate::qwen4_moe_kernels_error::Qwen4MoeKernelsError;

/// Arguments for `qwen4_bf16_expert_linear_gathering_rows`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Bf16ExpertLinearGatheringRows {
    pub token_input_rows: CudaDeviceRegion,
    pub grouped_row_token_indices: CudaDeviceRegion,
    pub expert_weights: CudaDeviceRegion,
    pub expert_tiles: ExpertTiles,
    pub routing: ExpertRouting,
    pub token_count: NonZeroU32,
    pub assignment_count: NonZeroU32,
    pub input_column_count: NonZeroU32,
    pub output_column_count: NonZeroU32,
    pub output_rows: CudaDeviceRegion,
}

impl Bf16ExpertLinearGatheringRows {
    pub(crate) const fn planned_launch(&self) -> PlannedKernelLaunch<Qwen4MoeKernel> {
        PlannedKernelLaunch {
            kernel: Qwen4MoeKernel::Bf16ExpertLinearGatheringRows,
            shape: GridAndBlockDimensions {
                block_count_x: self.routing.max_tile_count(self.assignment_count),
                block_count_y: self
                    .output_column_count
                    .get()
                    .div_ceil(QWEN4_MOE_BF16_OUTPUT_COLUMNS_PER_BLOCK),
                threads_per_block: QWEN4_MOE_BLOCK_THREADS,
            },
        }
    }

    pub(crate) fn validate(&self) -> Result<(), Qwen4MoeKernelsError> {
        let &Self {
            token_input_rows,
            grouped_row_token_indices,
            expert_weights,
            expert_tiles:
                ExpertTiles {
                    experts,
                    first_rows,
                    row_counts,
                    count,
                },
            routing,
            token_count,
            assignment_count,
            input_column_count,
            output_column_count,
            output_rows,
        } = self;
        let max_tiles = routing.max_tile_count(assignment_count);

        [
            BufferArgumentRequiredBytes {
                argument: Qwen4MoeBufferArgument::Bf16ExpertTokenInputRows,
                allocation: token_input_rows,
                required_byte_count: checked_region_byte_count(
                    &[token_count.get(), input_column_count.get()],
                    size_of::<u16>(),
                ),
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4MoeBufferArgument::Bf16ExpertGroupedRowTokenIndices,
                allocation: grouped_row_token_indices,
                required_byte_count: checked_region_byte_count(
                    &[assignment_count.get()],
                    size_of::<u32>(),
                ),
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4MoeBufferArgument::Bf16ExpertWeights,
                allocation: expert_weights,
                required_byte_count: checked_region_byte_count(
                    &[
                        routing.expert_count.get(),
                        output_column_count.get(),
                        input_column_count.get(),
                    ],
                    size_of::<u16>(),
                ),
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4MoeBufferArgument::Bf16ExpertTileExperts,
                allocation: experts,
                required_byte_count: checked_region_byte_count(&[max_tiles], size_of::<u32>()),
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4MoeBufferArgument::Bf16ExpertTileFirstRows,
                allocation: first_rows,
                required_byte_count: checked_region_byte_count(&[max_tiles], size_of::<u32>()),
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4MoeBufferArgument::Bf16ExpertTileRowCounts,
                allocation: row_counts,
                required_byte_count: checked_region_byte_count(&[max_tiles], size_of::<u32>()),
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4MoeBufferArgument::Bf16ExpertTileCount,
                allocation: count,
                required_byte_count: checked_region_byte_count(&[1], size_of::<u32>()),
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4MoeBufferArgument::Bf16ExpertOutputRows,
                allocation: output_rows,
                required_byte_count: checked_region_byte_count(
                    &[assignment_count.get(), output_column_count.get()],
                    size_of::<u16>(),
                ),
            },
        ]
        .into_iter()
        .try_for_each(BufferArgumentRequiredBytes::ensure_satisfied)
        .map_err(Qwen4MoeKernelsError::BufferArgumentRejected)
    }
}
