use serde::Deserialize;

#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
#[serde(deny_unknown_fields, rename_all = "snake_case")]
pub enum NativeOptionDescription {
    Absent,
    Text(String),
}

impl From<NativeOptionDescription> for Option<String> {
    fn from(native_option_description: NativeOptionDescription) -> Self {
        match native_option_description {
            NativeOptionDescription::Absent => None,
            NativeOptionDescription::Text(text) => Some(text),
        }
    }
}
