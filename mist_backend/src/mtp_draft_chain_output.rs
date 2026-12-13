use mist_token_sampler::sampled_token_logit::SampledTokenLogit;

/// Drafted token logits produced by a multi-step MTP draft chain, indexed `[sequence][depth]`.
#[derive(Clone, Debug, PartialEq)]
pub struct MtpDraftChainOutput {
    pub per_sequence_drafts: Vec<Vec<Option<SampledTokenLogit>>>,
}
