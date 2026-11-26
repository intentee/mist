use serde::Deserialize;

use crate::openai_json_schema_format::OpenAiJsonSchemaFormat;

#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum OpenAiResponseFormat {
    JsonObject,
    JsonSchema { json_schema: OpenAiJsonSchemaFormat },
    Text,
}
