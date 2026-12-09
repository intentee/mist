use std::num::NonZeroU32;

use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;

use crate::paged_attention_buffer_argument::PagedAttentionBufferArgument;
use crate::paged_attention_kernels_error::PagedAttentionKernelsError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TokenKeyRanges<TCount = NonZeroU32> {
    pub page_table: CudaDeviceRegion,
    pub page_table_entry_count: TCount,
    pub token_page_table_offsets: CudaDeviceRegion,
    pub token_positions: CudaDeviceRegion,
}

impl<TCount: CountExpression> TokenKeyRanges<TCount> {
    #[must_use]
    pub fn resolve(self, counts: &TCount::RoundCounts) -> TokenKeyRanges {
        let Self {
            page_table,
            page_table_entry_count,
            token_page_table_offsets,
            token_positions,
        } = self;

        TokenKeyRanges {
            page_table,
            page_table_entry_count: page_table_entry_count.resolve(counts),
            token_page_table_offsets,
            token_positions,
        }
    }
}

impl TokenKeyRanges {
    pub(crate) fn ensure_buffers_satisfied(
        &self,
        token_count: NonZeroU32,
        page_table_argument: PagedAttentionBufferArgument,
        token_page_table_offsets_argument: PagedAttentionBufferArgument,
        token_positions_argument: PagedAttentionBufferArgument,
    ) -> Result<(), PagedAttentionKernelsError> {
        let &Self {
            page_table,
            page_table_entry_count,
            token_page_table_offsets,
            token_positions,
        } = self;
        let token_byte_count = checked_region_byte_count(&[token_count.get()], size_of::<u32>());

        BufferArgumentRequiredBytes {
            argument: page_table_argument,
            allocation: page_table,
            required_byte_count: checked_region_byte_count(
                &[page_table_entry_count.get()],
                size_of::<u32>(),
            ),
        }
        .ensure_satisfied()
        .map_err(PagedAttentionKernelsError::BufferArgumentRejected)
        .and_then(|()| {
            BufferArgumentRequiredBytes {
                argument: token_page_table_offsets_argument,
                allocation: token_page_table_offsets,
                required_byte_count: token_byte_count,
            }
            .ensure_satisfied()
            .map_err(PagedAttentionKernelsError::BufferArgumentRejected)
        })
        .and_then(|()| {
            BufferArgumentRequiredBytes {
                argument: token_positions_argument,
                allocation: token_positions,
                required_byte_count: token_byte_count,
            }
            .ensure_satisfied()
            .map_err(PagedAttentionKernelsError::BufferArgumentRejected)
        })
    }
}

impl<TCount> WithoutBuffers for TokenKeyRanges<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            page_table: self.page_table.without_buffers(),
            token_page_table_offsets: self.token_page_table_offsets.without_buffers(),
            token_positions: self.token_positions.without_buffers(),
            ..self
        }
    }
}
