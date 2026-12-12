use serde::Deserialize;

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum ToolParameterType {
    #[serde(skip)]
    AnyJsonValue,
    Array,
    Boolean,
    Integer,
    Null,
    Number,
    Object,
    String,
}
