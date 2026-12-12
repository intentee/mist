use serde::Serialize;

use crate::openai_model::OpenAiModel;
use crate::openai_object::OpenAiObject;

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct OpenAiModelList {
    pub object: OpenAiObject,
    pub data: Vec<OpenAiModel>,
}
