/// Tokenized chat prompt paired with structural prefix boundary token counts.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EncodedChatPrompt {
    pub token_ids: Vec<u32>,
    pub prefix_boundary_token_counts: Vec<usize>,
}
