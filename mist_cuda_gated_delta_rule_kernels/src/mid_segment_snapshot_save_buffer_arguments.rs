use crate::gated_delta_rule_buffer_argument::GatedDeltaRuleBufferArgument;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MidSegmentSnapshotSaveBufferArguments {
    pub sequence_snapshot_starts: GatedDeltaRuleBufferArgument,
    pub sequence_snapshot_counts: GatedDeltaRuleBufferArgument,
    pub snapshot_token_counts_in_segment: GatedDeltaRuleBufferArgument,
    pub fragment_addresses: GatedDeltaRuleBufferArgument,
}
