use std::fmt;

use serde::Deserialize;
use serde::Deserializer;
use serde::de::IgnoredAny;
use serde::de::MapAccess;
use serde::de::SeqAccess;
use serde::de::Visitor;

struct KevSuiteTextVisitor;

impl<'de> Visitor<'de> for KevSuiteTextVisitor {
    type Value = KevSuiteText;

    fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        formatter.write_str("a string, or a JSON object or array of structured content")
    }

    fn visit_str<TError: serde::de::Error>(self, text: &str) -> Result<Self::Value, TError> {
        Ok(KevSuiteText::Text(text.to_owned()))
    }

    fn visit_seq<TSeqAccess: SeqAccess<'de>>(
        self,
        seq: TSeqAccess,
    ) -> Result<Self::Value, TSeqAccess::Error> {
        IgnoredAny
            .visit_seq(seq)
            .map(|IgnoredAny| KevSuiteText::NonText)
    }

    fn visit_map<TMapAccess: MapAccess<'de>>(
        self,
        map: TMapAccess,
    ) -> Result<Self::Value, TMapAccess::Error> {
        IgnoredAny
            .visit_map(map)
            .map(|IgnoredAny| KevSuiteText::NonText)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum KevSuiteText {
    Text(String),
    NonText,
}

impl<'de> Deserialize<'de> for KevSuiteText {
    fn deserialize<TDeserializer: Deserializer<'de>>(
        deserializer: TDeserializer,
    ) -> Result<Self, TDeserializer::Error> {
        deserializer.deserialize_any(KevSuiteTextVisitor)
    }
}

impl KevSuiteText {
    #[must_use]
    pub fn expressible_text(self) -> Option<String> {
        match self {
            Self::Text(text) => Some(text),
            Self::NonText => None,
        }
    }
}
