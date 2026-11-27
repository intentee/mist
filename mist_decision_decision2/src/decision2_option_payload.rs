use serde::Serialize;

use crate::decision2_error::Decision2Error;

#[derive(Serialize)]
pub struct Decision2OptionPayload {
    pub description: Option<String>,
    pub key: String,
}

impl Decision2OptionPayload {
    #[must_use]
    pub fn affirmative_option(description: String) -> Self {
        Self {
            description: Some(description),
            key: "true".to_owned(),
        }
    }

    #[must_use]
    pub fn negative_option(description: String) -> Self {
        Self {
            description: Some(description),
            key: "false".to_owned(),
        }
    }

    /// # Errors
    ///
    /// Returns [`Decision2Error::OptionNotSerializable`] when the payload cannot be serialized.
    pub fn segment_text(&self) -> Result<String, Decision2Error> {
        serde_json::to_string(self)
            .map_err(Decision2Error::OptionNotSerializable)
            .map(|option_json| format!("\n<option>\n{option_json}\n</option>"))
    }
}
