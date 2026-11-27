use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::buffer_requirement::BufferRequirement;
use crate::constants::MAX_GRID_BLOCK_COUNT_Y;
use crate::convolution_states::ConvolutionStates;
use crate::count_expression::CountExpression;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::fixed_launch_shape::FixedLaunchShape;
use crate::kernel_buffer_argument::KernelBufferArgument;
use crate::state_slot_sequences::StateSlotSequences;

#[derive(Clone, Copy, Debug)]
pub struct CausalConvolveChannels<TCount = NonZeroU32> {
    pub inputs: CudaDeviceRegion,
    pub channel_kernels: CudaDeviceRegion,
    pub token_count: TCount,
    pub sequences: StateSlotSequences<TCount>,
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
    pub(crate) fn validate(&self, fixed_shape: FixedLaunchShape) -> Result<(), CudaKernelsError> {
        let &Self {
            inputs,
            channel_kernels,
            token_count,
            sequences:
                StateSlotSequences {
                    token_starts,
                    token_counts,
                    state_slots,
                    sequence_count,
                },
            states:
                ConvolutionStates {
                    states,
                    state_slot_count,
                    channel_count,
                    kernel_size,
                },
            outputs,
        } = self;

        let [
            token_count,
            state_slot_count,
            channel_count,
            kernel_size,
            sequence_count,
        ] = [
            token_count.get(),
            state_slot_count.get(),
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

        (channel_block_count <= MAX_GRID_BLOCK_COUNT_Y)
            .then_some(())
            .ok_or(
                CudaKernelsError::CausalConvolveChannelsChannelBlocksPastGridLimit {
                    channel_block_count,
                    max_grid_block_count_y: MAX_GRID_BLOCK_COUNT_Y,
                },
            )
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
                            size_of::<f64>(),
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
                        argument: KernelBufferArgument::CausalConvolveChannelsSequenceStateSlots,
                        allocation: state_slots,
                        required_byte_count: sequence_byte_count,
                    },
                    BufferRequirement {
                        argument: KernelBufferArgument::CausalConvolveChannelsStates,
                        allocation: states,
                        required_byte_count: checked_region_byte_count(
                            &[
                                state_slot_count,
                                kernel_size.saturating_sub(1),
                                channel_count,
                            ],
                            size_of::<f32>(),
                        ),
                    },
                ]
                .into_iter()
                .try_for_each(BufferRequirement::ensure_satisfied)
            })
    }
}
