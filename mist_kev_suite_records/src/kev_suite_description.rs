use serde::Deserialize;
use serde::Deserializer;

use crate::kev_suite_text::KevSuiteText;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum KevSuiteDescription {
    Absent,
    Present(KevSuiteText),
}

impl KevSuiteDescription {
    #[must_use]
    pub fn description(self) -> Option<String> {
        match self {
            Self::Present(KevSuiteText::Text(text)) => Some(text),
            Self::Absent | Self::Present(KevSuiteText::NonText) => None,
        }
    }

    #[must_use]
    pub const fn is_non_text(&self) -> bool {
        matches!(self, Self::Present(KevSuiteText::NonText))
    }
}

impl<'de> Deserialize<'de> for KevSuiteDescription {
    fn deserialize<TDeserializer: Deserializer<'de>>(
        deserializer: TDeserializer,
    ) -> Result<Self, TDeserializer::Error> {
        Option::<KevSuiteText>::deserialize(deserializer)
            .map(|description| description.map_or(Self::Absent, Self::Present))
    }
}
