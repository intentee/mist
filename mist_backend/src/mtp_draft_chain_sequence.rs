use crate::mtp_draft_sequence::MtpDraftSequence;

/// One unconstrained sequence participating in a multi-step MTP draft chain (`d1 -> ... -> d_K`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MtpDraftChainSequence {
    pub initial_step: MtpDraftSequence,
    pub single_use_token_id: Option<u32>,
}
