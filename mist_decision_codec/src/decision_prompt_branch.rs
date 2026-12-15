use std::sync::Arc;

/// One encoded forward-pass branch for a question and option display permutation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DecisionPromptBranch {
    pub question_index: usize,
    pub displayed_option_indices: Vec<usize>,
    pub prompt_token_ids: Vec<u32>,
    pub explicit_snapshot_prefix_token_counts: Vec<usize>,
    pub option_label_token_ids: Arc<[u32]>,
}
