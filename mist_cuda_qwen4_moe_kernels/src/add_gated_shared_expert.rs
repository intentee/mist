use std::num::NonZeroU32;

use mist_cuda_cubin_kernel_launcher::grid_and_block_dimensions::GridAndBlockDimensions;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;

use crate::constants::QWEN4_MOE_BLOCK_THREADS;
use crate::qwen4_moe_buffer_argument::Qwen4MoeBufferArgument;
use crate::qwen4_moe_kernel::Qwen4MoeKernel;
use crate::qwen4_moe_kernels_error::Qwen4MoeKernelsError;

/// Arguments for `qwen4_add_gated_shared_expert`: `combined = routed + shared_gate * shared`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AddGatedSharedExpert {
    pub routed_output: CudaDeviceRegion,
    pub shared_output: CudaDeviceRegion,
    pub shared_expert_gate_scales: CudaDeviceRegion,
    pub hidden_size: NonZeroU32,
    pub token_count: NonZeroU32,
    pub combined_output: CudaDeviceRegion,
}

impl AddGatedSharedExpert {
    pub(crate) const fn planned_launch(&self) -> PlannedKernelLaunch<Qwen4MoeKernel> {
        PlannedKernelLaunch {
            kernel: Qwen4MoeKernel::AddGatedSharedExpert,
            shape: GridAndBlockDimensions {
                block_count_x: self.token_count.get(),
                block_count_y: 1,
                threads_per_block: QWEN4_MOE_BLOCK_THREADS,
            },
        }
    }

    pub(crate) fn validate(&self) -> Result<(), Qwen4MoeKernelsError> {
        let &Self {
            routed_output,
            shared_output,
            shared_expert_gate_scales,
            hidden_size,
            token_count,
            combined_output,
        } = self;
        let bf16_rows =
            checked_region_byte_count(&[token_count.get(), hidden_size.get()], size_of::<u16>());

        [
            BufferArgumentRequiredBytes {
                argument: Qwen4MoeBufferArgument::AddGatedRoutedOutput,
                allocation: routed_output,
                required_byte_count: bf16_rows,
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4MoeBufferArgument::AddGatedSharedOutput,
                allocation: shared_output,
                required_byte_count: bf16_rows,
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4MoeBufferArgument::AddGatedSharedExpertGateScales,
                allocation: shared_expert_gate_scales,
                required_byte_count: checked_region_byte_count(
                    &[token_count.get()],
                    size_of::<f32>(),
                ),
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4MoeBufferArgument::AddGatedCombinedOutput,
                allocation: combined_output,
                required_byte_count: bf16_rows,
            },
        ]
        .into_iter()
        .try_for_each(BufferArgumentRequiredBytes::ensure_satisfied)
        .map_err(Qwen4MoeKernelsError::BufferArgumentRejected)
    }
}
