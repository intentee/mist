use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_segment_chunk::segment_chunk::SegmentChunk;

use crate::buffer_requirement::BufferRequirement;
use crate::constants::CONVOLUTION_TOKEN_CHUNK_TOKENS;
use crate::constants::MAX_GRID_BLOCK_COUNT_Y;
use crate::convolution_states::ConvolutionStates;
use crate::count_expression::CountExpression;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::fixed_launch_shape::FixedLaunchShape;
use crate::kernel_buffer_argument::KernelBufferArgument;
use crate::segment_chunks::SegmentChunks;
use crate::slotted_sequences::SlottedSequences;
use crate::without_buffers::WithoutBuffers;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CausalConvolveChannels<TCount = NonZeroU32> {
    pub inputs: CudaDeviceRegion,
    pub channel_kernels: CudaDeviceRegion,
    pub token_count: TCount,
    pub sequences: SlottedSequences<TCount>,
    pub token_chunks: SegmentChunks<TCount>,
    pub states: ConvolutionStates,
    pub outputs: CudaDeviceRegion,
}

impl<TCount: CountExpression> CausalConvolveChannels<TCount> {
    #[must_use]
    pub fn resolve(self, counts: &TCount::RoundCounts) -> CausalConvolveChannels {
        let Self {
            inputs,
            channel_kernels,
            token_count,
            sequences,
            token_chunks,
            states,
            outputs,
        } = self;

        CausalConvolveChannels {
            inputs,
            channel_kernels,
            token_count: token_count.resolve(counts),
            sequences: sequences.resolve(counts),
            token_chunks: token_chunks.resolve(counts),
            states,
            outputs,
        }
    }
}

impl CausalConvolveChannels {
    pub fn token_chunks_of_segment(
        sequence: u32,
        token_count: u32,
    ) -> impl Iterator<Item = SegmentChunk> {
        (0..token_count.div_ceil(CONVOLUTION_TOKEN_CHUNK_TOKENS)).map(move |chunk_of_segment| {
            SegmentChunk {
                sequence,
                chunk_of_segment,
            }
        })
    }

    pub(crate) fn ensure_buffers(&self) -> Result<(), CudaKernelsError> {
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
            token_chunks,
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
        let activation_byte_count =
            checked_region_byte_count(&[token_count, channel_count], size_of::<u16>());
        let sequence_byte_count = checked_region_byte_count(&[sequence_count], size_of::<u32>());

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
        .and_then(|()| {
            token_chunks.ensure_region_holds_chunk_count(
                KernelBufferArgument::CausalConvolveChannelsSegmentChunks,
            )
        })
        .and_then(|()| {
            fragments.validate(
                1,
                KernelBufferArgument::CausalConvolveChannelsStateFragmentAddresses,
            )
        })
    }

    pub(crate) fn validate(&self, fixed_shape: FixedLaunchShape) -> Result<(), CudaKernelsError> {
        self.ensure_shape(fixed_shape)
            .and_then(|()| self.ensure_buffers())
    }

    fn ensure_shape(
        &self,
        FixedLaunchShape {
            block_count_y: channel_block_count,
            ..
        }: FixedLaunchShape,
    ) -> Result<(), CudaKernelsError> {
        let kernel_size = self.states.kernel_size.get();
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
    }
}

impl<TCount> WithoutBuffers for CausalConvolveChannels<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            inputs: self.inputs.without_buffers(),
            channel_kernels: self.channel_kernels.without_buffers(),
            sequences: self.sequences.without_buffers(),
            token_chunks: self.token_chunks.without_buffers(),
            states: self.states.without_buffers(),
            outputs: self.outputs.without_buffers(),
            ..self
        }
    }
}
