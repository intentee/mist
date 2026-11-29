use std::ffi::c_uint;
use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::buffer_requirement::BufferRequirement;
use crate::constants::CONVOLUTION_TOKEN_CHUNK_TOKENS;
use crate::constants::MAX_GRID_BLOCK_COUNT_Y;
use crate::convolution_states::ConvolutionStates;
use crate::count_expression::CountExpression;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::fixed_launch_shape::FixedLaunchShape;
use crate::kernel_buffer_argument::KernelBufferArgument;
use crate::slotted_sequences::SlottedSequences;

#[derive(Clone, Copy, Debug)]
pub struct CausalConvolveChannels<TCount = NonZeroU32> {
    pub inputs: CudaDeviceRegion,
    pub channel_kernels: CudaDeviceRegion,
    pub token_count: TCount,
    pub sequences: SlottedSequences<TCount>,
    pub states: ConvolutionStates,
    pub outputs: CudaDeviceRegion,
}

impl<TCount: CountExpression> CausalConvolveChannels<TCount> {
    #[must_use]
    pub fn resolve(self, counts: TCount::Counts) -> CausalConvolveChannels {
        let Self {
            inputs,
            channel_kernels,
            token_count,
            sequences,
            states,
            outputs,
        } = self;

        CausalConvolveChannels {
            inputs,
            channel_kernels,
            token_count: token_count.resolve(counts),
            sequences: sequences.resolve(counts),
            states,
            outputs,
        }
    }
}

impl CausalConvolveChannels {
    pub(crate) const fn max_token_chunks_per_sequence(&self) -> c_uint {
        self.token_count
            .get()
            .saturating_sub(self.sequences.sequence_count.get())
            .saturating_add(1)
            .div_ceil(CONVOLUTION_TOKEN_CHUNK_TOKENS)
    }

    pub(crate) fn validate(&self, fixed_shape: FixedLaunchShape) -> Result<(), CudaKernelsError> {
        let &Self {
            inputs,
            channel_kernels,
            token_count,
            sequences:
                SlottedSequences {
                    token_starts,
                    token_counts,
                    sequence_slots,
                    sequence_count,
                },
            states:
                ConvolutionStates {
                    fragments,
                    channel_count,
                    kernel_size,
                },
            outputs,
        } = self;

        let [token_count, channel_count, kernel_size, sequence_count] = [
            token_count.get(),
            channel_count.get(),
            kernel_size.get(),
            sequence_count.get(),
        ];
        let FixedLaunchShape {
            block_count_y: channel_block_count,
            ..
        } = fixed_shape;
        let activation_byte_count =
            checked_region_byte_count(&[token_count, channel_count], size_of::<u16>());
        let sequence_byte_count = checked_region_byte_count(&[sequence_count], size_of::<u32>());

        let history_token_count = kernel_size.saturating_sub(1);

        (channel_block_count <= MAX_GRID_BLOCK_COUNT_Y)
            .then_some(())
            .ok_or(
                CudaKernelsError::CausalConvolveChannelsChannelBlocksPastGridLimit {
                    channel_block_count,
                    max_grid_block_count_y: MAX_GRID_BLOCK_COUNT_Y,
                },
            )
            .and_then(|()| {
                (history_token_count <= CONVOLUTION_TOKEN_CHUNK_TOKENS)
                    .then_some(())
                    .ok_or(
                        CudaKernelsError::CausalConvolveChannelsHistoryLongerThanTokenChunk {
                            kernel_size,
                            history_token_count,
                            token_chunk_tokens: CONVOLUTION_TOKEN_CHUNK_TOKENS,
                        },
                    )
            })
            .and_then(|()| {
                [
                    BufferRequirement {
                        argument: KernelBufferArgument::CausalConvolveChannelsInputs,
                        allocation: inputs,
                        required_byte_count: activation_byte_count,
                    },
                    BufferRequirement {
                        argument: KernelBufferArgument::CausalConvolveChannelsOutputs,
                        allocation: outputs,
                        required_byte_count: activation_byte_count,
                    },
                    BufferRequirement {
                        argument: KernelBufferArgument::CausalConvolveChannelsChannelKernels,
                        allocation: channel_kernels,
                        required_byte_count: checked_region_byte_count(
                            &[channel_count, kernel_size],
                            size_of::<f32>(),
                        ),
                    },
                    BufferRequirement {
                        argument: KernelBufferArgument::CausalConvolveChannelsSequenceTokenStarts,
                        allocation: token_starts,
                        required_byte_count: sequence_byte_count,
                    },
                    BufferRequirement {
                        argument: KernelBufferArgument::CausalConvolveChannelsSequenceTokenCounts,
                        allocation: token_counts,
                        required_byte_count: sequence_byte_count,
                    },
                    BufferRequirement {
                        argument: KernelBufferArgument::CausalConvolveChannelsSequenceSlots,
                        allocation: sequence_slots,
                        required_byte_count: sequence_byte_count,
                    },
                ]
                .into_iter()
                .try_for_each(BufferRequirement::ensure_satisfied)
            })
            .and_then(|()| {
                fragments.validate(
                    1,
                    KernelBufferArgument::CausalConvolveChannelsStateFragmentAddresses,
                )
            })
    }
}
