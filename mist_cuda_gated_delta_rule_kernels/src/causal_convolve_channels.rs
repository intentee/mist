use std::num::NonZeroU32;

use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_cuda_cubin_kernel_launcher::constants::MAX_GRID_BLOCK_COUNT_Y;
use mist_cuda_cubin_kernel_launcher::fixed_launch_shape::FixedLaunchShape;
use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;
use mist_segment_chunk::segment_chunk::SegmentChunk;

use crate::constants::CONVOLUTION_MAX_KERNEL_SIZE;
use crate::constants::CONVOLUTION_TOKEN_CHUNK_TOKENS;
use crate::convolution_states::ConvolutionStates;
use crate::gated_delta_rule_buffer_argument::GatedDeltaRuleBufferArgument;
use crate::gated_delta_rule_kernels_error::GatedDeltaRuleKernelsError;
use crate::mid_segment_snapshot_save_buffer_arguments::MidSegmentSnapshotSaveBufferArguments;
use crate::mid_segment_snapshot_saves::MidSegmentSnapshotSaves;
use crate::segment_chunks::SegmentChunks;
use crate::slotted_sequences::SlottedSequences;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CausalConvolveChannels<TCount = NonZeroU32> {
    pub inputs: CudaDeviceRegion,
    pub channel_kernels: CudaDeviceRegion,
    pub token_count: TCount,
    pub sequences: SlottedSequences<TCount>,
    pub token_chunks: SegmentChunks<TCount>,
    pub states: ConvolutionStates,
    pub mid_segment_snapshot_saves: MidSegmentSnapshotSaves,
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
            mid_segment_snapshot_saves,
            outputs,
        } = self;

        CausalConvolveChannels {
            inputs,
            channel_kernels,
            token_count: token_count.resolve(counts),
            sequences: sequences.resolve(counts),
            token_chunks: token_chunks.resolve(counts),
            states,
            mid_segment_snapshot_saves,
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

    pub(crate) fn ensure_buffers(&self) -> Result<(), GatedDeltaRuleKernelsError> {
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
            mid_segment_snapshot_saves,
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
            BufferArgumentRequiredBytes {
                argument: GatedDeltaRuleBufferArgument::CausalConvolveChannelsInputs,
                allocation: inputs,
                required_byte_count: activation_byte_count,
            },
            BufferArgumentRequiredBytes {
                argument: GatedDeltaRuleBufferArgument::CausalConvolveChannelsOutputs,
                allocation: outputs,
                required_byte_count: activation_byte_count,
            },
            BufferArgumentRequiredBytes {
                argument: GatedDeltaRuleBufferArgument::CausalConvolveChannelsChannelKernels,
                allocation: channel_kernels,
                required_byte_count: checked_region_byte_count(
                    &[channel_count, kernel_size],
                    size_of::<f32>(),
                ),
            },
            BufferArgumentRequiredBytes {
                argument: GatedDeltaRuleBufferArgument::CausalConvolveChannelsSequenceTokenStarts,
                allocation: token_starts,
                required_byte_count: sequence_byte_count,
            },
            BufferArgumentRequiredBytes {
                argument: GatedDeltaRuleBufferArgument::CausalConvolveChannelsSequenceTokenCounts,
                allocation: token_counts,
                required_byte_count: sequence_byte_count,
            },
            BufferArgumentRequiredBytes {
                argument: GatedDeltaRuleBufferArgument::CausalConvolveChannelsSequenceSlots,
                allocation: sequence_slots,
                required_byte_count: sequence_byte_count,
            },
        ]
        .into_iter()
        .try_for_each(BufferArgumentRequiredBytes::ensure_satisfied)
.map_err(GatedDeltaRuleKernelsError::BufferArgumentRejected)
        .and_then(|()| {
            token_chunks.ensure_region_holds_chunk_count(
                GatedDeltaRuleBufferArgument::CausalConvolveChannelsSegmentChunks,
            )
        })
        .and_then(|()| {
            fragments.validate(
                1,
                GatedDeltaRuleBufferArgument::CausalConvolveChannelsStateFragmentAddresses,
            )
        })
        .and_then(|()| {
            mid_segment_snapshot_saves.validate(
                sequence_count,
                fragments.fragments_per_sequence_slot,
                MidSegmentSnapshotSaveBufferArguments {
                    sequence_snapshot_starts:
                        GatedDeltaRuleBufferArgument::CausalConvolveChannelsSequenceMidSegmentSnapshotStarts,
                    sequence_snapshot_counts:
                        GatedDeltaRuleBufferArgument::CausalConvolveChannelsSequenceMidSegmentSnapshotCounts,
                    snapshot_token_counts_in_segment: GatedDeltaRuleBufferArgument::CausalConvolveChannelsMidSegmentSnapshotTokenCountsInSegment,
                    fragment_addresses:
                        GatedDeltaRuleBufferArgument::CausalConvolveChannelsMidSegmentSnapshotFragmentAddresses,
                },
            )
        })
    }

    pub(crate) fn validate(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> Result<(), GatedDeltaRuleKernelsError> {
        self.ensure_shape(fixed_shape)
            .and_then(|()| self.ensure_buffers())
    }

    fn ensure_shape(
        &self,
        FixedLaunchShape {
            block_count_y: channel_block_count,
            ..
        }: FixedLaunchShape,
    ) -> Result<(), GatedDeltaRuleKernelsError> {
        let kernel_size = self.states.kernel_size.get();

        (channel_block_count <= MAX_GRID_BLOCK_COUNT_Y)
            .then_some(())
            .ok_or(
                GatedDeltaRuleKernelsError::CausalConvolveChannelsChannelBlocksPastGridLimit {
                    channel_block_count,
                    max_grid_block_count_y: MAX_GRID_BLOCK_COUNT_Y,
                },
            )
            .and_then(|()| {
                (kernel_size <= CONVOLUTION_MAX_KERNEL_SIZE)
                    .then_some(())
                    .ok_or(
                    GatedDeltaRuleKernelsError::CausalConvolveChannelsKernelLongerThanItsMaximum {
                        kernel_size,
                        max_kernel_size: CONVOLUTION_MAX_KERNEL_SIZE,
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
            mid_segment_snapshot_saves: self.mid_segment_snapshot_saves.without_buffers(),
            outputs: self.outputs.without_buffers(),
            ..self
        }
    }
}
