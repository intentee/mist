use serde::Serialize;

#[derive(Serialize)]
pub struct ClefOptionPayload<'option> {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<&'option str>,
    pub option_id: &'option str,
}
