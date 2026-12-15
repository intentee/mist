use mist_token_sampler::token_logit::TokenLogit;

/// Displayed option permutation and corresponding selected token logits returned for one forward-pass branch.
#[derive(Clone, Copy, Debug)]
pub struct DecisionBranchLogits<'branch> {
    pub displayed_option_indices: &'branch [usize],
    pub token_logits: &'branch [TokenLogit],
}
