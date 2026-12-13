use crate::mtp_draft_readout::MtpDraftReadout;
use crate::sequence_pages_source::SequencePagesSource;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MtpDraftSequence {
    pub sequence_slot: u32,
    pub pages_source: SequencePagesSource,
    pub first_mtp_position: u32,
    pub token_ids: Vec<u32>,
    pub is_true_pair_pass: bool,
    pub reset_speculative_tail_from_committed: bool,
    pub draft_readout: Option<MtpDraftReadout>,
}
