#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GrammarCapture {
    pub name: String,
    pub value: Vec<u8>,
}
