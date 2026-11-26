#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DecodedToken {
    Text { completed_text: String },
    Control { token_id: u32 },
}
