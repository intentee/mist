#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ValidationOutcome {
    JsonSchemaValidated { text_pieces: Vec<String> },
    NotRequested,
}
