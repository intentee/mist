#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MacroDefinition {
    pub name: &'static str,
    pub value: u32,
}

impl MacroDefinition {
    #[must_use]
    pub fn definition_argument(&self) -> String {
        format!("-D{}={}", self.name, self.value)
    }
}
