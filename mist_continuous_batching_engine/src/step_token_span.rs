#[derive(Clone, Copy)]
pub struct StepTokenSpan {
    pub first_new_token_index: usize,
    pub new_token_count: usize,
    pub next_cached_token_count: usize,
}
