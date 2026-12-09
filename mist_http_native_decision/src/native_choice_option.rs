use serde::Deserialize;

use mist_decision_request::choice_option::ChoiceOption;

use crate::native_option_description::NativeOptionDescription;

#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct NativeChoiceOption {
    pub key: String,
    pub description: NativeOptionDescription,
}

impl From<NativeChoiceOption> for ChoiceOption {
    fn from(NativeChoiceOption { key, description }: NativeChoiceOption) -> Self {
        Self {
            key,
            description: description.into(),
        }
    }
}
