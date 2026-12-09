use std::num::NonZeroU32;

use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_cuda_cubin_kernel_launcher::constants::MAX_GRID_BLOCK_COUNT_Y;
use mist_cuda_cubin_kernel_launcher::constants::MAX_THREADS_PER_BLOCK;
use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;

use crate::kv_cells::KvCells;
use crate::paged_attention_buffer_argument::PagedAttentionBufferArgument;
use crate::paged_attention_kernels_error::PagedAttentionKernelsError;
use crate::token_key_ranges::TokenKeyRanges;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WriteKvCells<TCount = NonZeroU32> {
    pub new_keys: CudaDeviceRegion,
    pub new_values: CudaDeviceRegion,
    pub token_count: TCount,
    pub kv_cells: KvCells,
    pub token_key_ranges: TokenKeyRanges<TCount>,
}

impl<TCount: CountExpression> WriteKvCells<TCount> {
    #[must_use]
    pub fn resolve(self, counts: &TCount::RoundCounts) -> WriteKvCells {
        let Self {
            new_keys,
            new_values,
            token_count,
            kv_cells,
            token_key_ranges,
        } = self;

        WriteKvCells {
            new_keys,
            new_values,
            token_count: token_count.resolve(counts),
            kv_cells,
            token_key_ranges: token_key_ranges.resolve(counts),
        }
    }
}

impl WriteKvCells {
    pub(crate) fn validate(&self) -> Result<(), PagedAttentionKernelsError> {
        let &Self {
            new_keys,
            new_values,
            token_count,
            kv_cells:
                kv_cells @ KvCells {
                    key_cells,
                    value_cells,
                    key_value_head_count,
                    head_dimension,
                    ..
                },
            token_key_ranges,
        } = self;

        let key_value_head_count = key_value_head_count.get();
        let head_dimension = head_dimension.get();
        let slot_element_count = key_value_head_count.saturating_mul(head_dimension);
        let new_byte_count =
            checked_region_byte_count(&[token_count.get(), slot_element_count], size_of::<u16>());
        let slot_byte_count = kv_cells.required_cell_byte_count();

        (head_dimension <= MAX_THREADS_PER_BLOCK)
            .then_some(())
            .ok_or(
                PagedAttentionKernelsError::WriteKvCellsHeadDimensionPastBlockLimit {
                    head_dimension,
                    max_threads_per_block: MAX_THREADS_PER_BLOCK,
                },
            )
            .and_then(|()| {
                (key_value_head_count <= MAX_GRID_BLOCK_COUNT_Y)
                    .then_some(())
                    .ok_or(
                        PagedAttentionKernelsError::WriteKvCellsKeyValueHeadCountPastGridLimit {
                            key_value_head_count,
                            max_grid_block_count_y: MAX_GRID_BLOCK_COUNT_Y,
                        },
                    )
            })
            .and_then(|()| {
                BufferArgumentRequiredBytes {
                    argument: PagedAttentionBufferArgument::WriteKvCellsNewKeys,
                    allocation: new_keys,
                    required_byte_count: new_byte_count,
                }
                .ensure_satisfied()
                .map_err(PagedAttentionKernelsError::BufferArgumentRejected)
            })
            .and_then(|()| {
                BufferArgumentRequiredBytes {
                    argument: PagedAttentionBufferArgument::WriteKvCellsNewValues,
                    allocation: new_values,
                    required_byte_count: new_byte_count,
                }
                .ensure_satisfied()
                .map_err(PagedAttentionKernelsError::BufferArgumentRejected)
            })
            .and_then(|()| {
                token_key_ranges.ensure_buffers_satisfied(
                    token_count,
                    PagedAttentionBufferArgument::WriteKvCellsPageTable,
                    PagedAttentionBufferArgument::WriteKvCellsTokenPageTableOffsets,
                    PagedAttentionBufferArgument::WriteKvCellsTokenPositions,
                )
            })
            .and_then(|()| {
                BufferArgumentRequiredBytes {
                    argument: PagedAttentionBufferArgument::WriteKvCellsKeyCells,
                    allocation: key_cells,
                    required_byte_count: slot_byte_count,
                }
                .ensure_satisfied()
                .map_err(PagedAttentionKernelsError::BufferArgumentRejected)
            })
            .and_then(|()| {
                BufferArgumentRequiredBytes {
                    argument: PagedAttentionBufferArgument::WriteKvCellsValueCells,
                    allocation: value_cells,
                    required_byte_count: slot_byte_count,
                }
                .ensure_satisfied()
                .map_err(PagedAttentionKernelsError::BufferArgumentRejected)
            })
            .and_then(|()| {
                kv_cells.element.ensure_scale_buffers(
                    PagedAttentionBufferArgument::WriteKvCellsKeyScale,
                    PagedAttentionBufferArgument::WriteKvCellsValueScale,
                )
            })
    }
}

impl<TCount> WithoutBuffers for WriteKvCells<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            new_keys: self.new_keys.without_buffers(),
            new_values: self.new_values.without_buffers(),
            kv_cells: self.kv_cells.without_buffers(),
            token_key_ranges: self.token_key_ranges.without_buffers(),
            ..self
        }
    }
}
