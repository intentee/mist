use std::num::NonZeroU32;

use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;

use crate::attention_kernel_choice::AttentionKernelChoice;
use crate::constants::ATTENTION_TILING;
use crate::paged_attention_buffer_argument::PagedAttentionBufferArgument;
use crate::paged_attention_kernel::PagedAttentionKernel;
use crate::paged_attention_kernels_error::PagedAttentionKernelsError;
use crate::static_kv_cache_scales::StaticKvCacheScales;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum KvCacheElement {
    Bf16,
    Fp8E4m3(StaticKvCacheScales),
}

impl KvCacheElement {
    pub(crate) const fn decode_round_attention_kernel(self) -> PagedAttentionKernel {
        match self {
            Self::Bf16 => PagedAttentionKernel::AttendHeadsOverBf16KvCells,
            Self::Fp8E4m3(_) => PagedAttentionKernel::AttendHeadsOverFp8E4m3KvCells,
        }
    }

    pub(crate) const fn element_byte_count(self) -> usize {
        match self {
            Self::Bf16 => size_of::<u16>(),
            Self::Fp8E4m3(_) => size_of::<u8>(),
        }
    }

    pub(crate) fn ensure_scale_buffers(
        self,
        key_scale_argument: PagedAttentionBufferArgument,
        value_scale_argument: PagedAttentionBufferArgument,
    ) -> Result<(), PagedAttentionKernelsError> {
        match self {
            Self::Bf16 => Ok(()),
            Self::Fp8E4m3(StaticKvCacheScales {
                key_scale,
                value_scale,
            }) => [
                BufferArgumentRequiredBytes {
                    argument: key_scale_argument,
                    allocation: key_scale,
                    required_byte_count: Some(size_of::<f32>()),
                },
                BufferArgumentRequiredBytes {
                    argument: value_scale_argument,
                    allocation: value_scale,
                    required_byte_count: Some(size_of::<f32>()),
                },
            ]
            .into_iter()
            .try_for_each(BufferArgumentRequiredBytes::ensure_satisfied)
            .map_err(PagedAttentionKernelsError::BufferArgumentRejected),
        }
    }

    pub(crate) const fn multi_token_tile_round_attention_kernel(self) -> AttentionKernelChoice {
        match self {
            Self::Bf16 => AttentionKernelChoice {
                kernel: PagedAttentionKernel::AttendHeadsOverBf16KvCellsInRowBlockPairs,
                row_blocks_per_thread_block: ATTENTION_TILING.row_blocks_per_paired_thread_block,
            },
            Self::Fp8E4m3(_) => AttentionKernelChoice {
                kernel: PagedAttentionKernel::AttendHeadsOverFp8E4m3KvCells,
                row_blocks_per_thread_block: NonZeroU32::MIN,
            },
        }
    }

    pub(crate) fn scale_device_pointers(self) -> Vec<u64> {
        match self {
            Self::Bf16 => Vec::new(),
            Self::Fp8E4m3(StaticKvCacheScales {
                key_scale,
                value_scale,
            }) => vec![key_scale.device_pointer, value_scale.device_pointer],
        }
    }

    pub(crate) const fn write_kernel(self) -> PagedAttentionKernel {
        match self {
            Self::Bf16 => PagedAttentionKernel::WriteBf16KvCells,
            Self::Fp8E4m3(_) => PagedAttentionKernel::WriteFp8E4m3KvCells,
        }
    }
}

impl WithoutBuffers for KvCacheElement {
    fn without_buffers(self) -> Self {
        match self {
            Self::Bf16 => Self::Bf16,
            Self::Fp8E4m3(fp8_e4m3) => Self::Fp8E4m3(fp8_e4m3.without_buffers()),
        }
    }
}
