use crate::kernel_buffer_argument::KernelBufferArgument;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MidSegmentSnapshotSaveBufferArguments {
    pub sequence_snapshot_starts: KernelBufferArgument,
    pub sequence_snapshot_counts: KernelBufferArgument,
    pub snapshot_token_counts_in_segment: KernelBufferArgument,
    pub fragment_addresses: KernelBufferArgument,
}
