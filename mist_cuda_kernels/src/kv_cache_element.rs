use crate::buffer_requirement::BufferRequirement;
use crate::cuda_kernel::CudaKernel;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::kernel_buffer_argument::KernelBufferArgument;
use crate::static_kv_cache_scales::StaticKvCacheScales;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum KvCacheElement {
    Bf16,
    Fp8E4m3(StaticKvCacheScales),
}

impl KvCacheElement {
    pub(crate) const fn element_byte_count(self) -> usize {
        match self {
            Self::Bf16 => size_of::<u16>(),
            Self::Fp8E4m3(_) => size_of::<u8>(),
        }
    }

    pub(crate) fn ensure_scale_buffers(
        self,
        key_scale_argument: KernelBufferArgument,
        value_scale_argument: KernelBufferArgument,
    ) -> Result<(), CudaKernelsError> {
        match self {
            Self::Bf16 => Ok(()),
            Self::Fp8E4m3(StaticKvCacheScales {
                key_scale,
                value_scale,
            }) => [
                BufferRequirement {
                    argument: key_scale_argument,
                    allocation: key_scale,
                    required_byte_count: Some(size_of::<f32>()),
                },
                BufferRequirement {
                    argument: value_scale_argument,
                    allocation: value_scale,
                    required_byte_count: Some(size_of::<f32>()),
                },
            ]
            .into_iter()
            .try_for_each(BufferRequirement::ensure_satisfied),
        }
    }

    pub(crate) const fn query_head_attention_kernel(self) -> CudaKernel {
        match self {
            Self::Bf16 => CudaKernel::AttendHeadsOverBf16KvCells,
            Self::Fp8E4m3(_) => CudaKernel::AttendHeadsOverFp8E4m3KvCells,
        }
    }

    pub(crate) const fn query_head_group_attention_kernel(self) -> CudaKernel {
        match self {
            Self::Bf16 => CudaKernel::AttendOneTokenQueryHeadGroupsOverBf16KvCells,
            Self::Fp8E4m3(_) => CudaKernel::AttendOneTokenQueryHeadGroupsOverFp8E4m3KvCells,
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

    pub(crate) const fn write_kernel(self) -> CudaKernel {
        match self {
            Self::Bf16 => CudaKernel::WriteBf16KvCells,
            Self::Fp8E4m3(_) => CudaKernel::WriteFp8E4m3KvCells,
        }
    }
}
