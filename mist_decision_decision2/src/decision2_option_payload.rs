use serde::Serialize;

#[derive(Serialize)]
pub struct Decision2OptionPayload {
    pub description: Option<String>,
    pub key: String,
}
