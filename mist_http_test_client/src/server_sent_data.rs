use serde_json::Value;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ServerSentData {
    Done,
    Json { value: Value },
}
