use std::num::NonZeroU32;

use crate::paged_attention_kernel::PagedAttentionKernel;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AttentionKernelChoice {
    pub kernel: PagedAttentionKernel,
    pub row_blocks_per_thread_block: NonZeroU32,
}
