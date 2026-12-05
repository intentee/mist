#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CapacityPlanJson {
    text: String,
}

impl CapacityPlanJson {
    pub(crate) const fn new(text: String) -> Self {
        Self { text }
    }

    #[must_use]
    pub fn text(&self) -> &str {
        &self.text
    }
}
