#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ValidatedOutput {
    JsonSchema { text_pieces: Vec<String> },
    Unvalidated,
}
