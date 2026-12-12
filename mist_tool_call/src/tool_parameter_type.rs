use serde::Deserialize;

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum ToolParameterType {
    Array,
    Boolean,
    Integer,
    #[serde(skip)]
    JsonSchema,
    Null,
    Number,
    Object,
    String,
}
