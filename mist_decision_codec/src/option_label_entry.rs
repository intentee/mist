/// Single-token option label and optional leading-space variant resolved from a model tokenizer.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OptionLabelEntry {
    pub label: String,
    pub primary_token_id: u32,
    pub leading_space_token_id: Option<u32>,
}
