use serde::Serialize;

use crate::clef_error::ClefError;

#[derive(Serialize)]
pub struct ClefOptionPayload<'option> {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<&'option str>,
    pub option_id: &'option str,
}

impl<'option> ClefOptionPayload<'option> {
    pub const fn affirmative_option(description: &'option str) -> Self {
        Self {
            description: Some(description),
            option_id: "true",
        }
    }

    pub const fn negative_option(description: &'option str) -> Self {
        Self {
            description: Some(description),
            option_id: "false",
        }
    }

    pub fn json(&self) -> Result<String, ClefError> {
        serde_json::to_string(self).map_err(ClefError::OptionNotSerializable)
    }
}
