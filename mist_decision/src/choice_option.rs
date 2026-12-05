#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct ChoiceOption {
    pub key: String,
    pub description: Option<String>,
}
