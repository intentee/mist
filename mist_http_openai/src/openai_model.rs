use serde::Serialize;

use crate::openai_object::OpenAiObject;

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct OpenAiModel {
    pub id: String,
    pub object: OpenAiObject,
    pub created: u64,
    pub owned_by: &'static str,
}
