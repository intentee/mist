use serde_json::Value;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum OutputGrammar {
    Lark { source: String },
    JsonSchema { schema: Value },
    RegularExpression { pattern: String },
}
