#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NvccMacroDefinition {
    pub name: String,
    pub value: u32,
}

impl NvccMacroDefinition {
    #[must_use]
    pub fn nvcc_argument(&self) -> String {
        format!("--define-macro={}={}", self.name, self.value)
    }
}
