use serde_json::Value;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ToolParameter {
    pub name: String,
    pub schema: Value,
    pub required: bool,
}
