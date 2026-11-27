#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MacroDefinition {
    pub name: String,
    pub value: i64,
}

impl MacroDefinition {
    #[must_use]
    pub fn definition_argument(&self) -> String {
        format!("-D{}={}", self.name, self.value)
    }
}
