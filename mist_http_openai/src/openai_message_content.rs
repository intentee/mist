use std::fmt;

use serde::Deserialize;
use serde::Deserializer;
use serde::de;
use serde::de::SeqAccess;
use serde::de::Visitor;

use crate::openai_text_content_part::OpenAiTextContentPart;

/// Text content of an `OpenAI` chat message, given either as a string or as text content parts.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum OpenAiMessageContent {
    Text(String),
    Parts(Vec<OpenAiTextContentPart>),
}

impl<'de> Deserialize<'de> for OpenAiMessageContent {
    fn deserialize<TDeserializer>(deserializer: TDeserializer) -> Result<Self, TDeserializer::Error>
    where
        TDeserializer: Deserializer<'de>,
    {
        struct ContentVisitor;

        impl<'de> Visitor<'de> for ContentVisitor {
            type Value = OpenAiMessageContent;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a string or an array of text content parts")
            }

            fn visit_str<TError>(self, value: &str) -> Result<Self::Value, TError>
            where
                TError: de::Error,
            {
                Ok(OpenAiMessageContent::Text(value.to_owned()))
            }

            fn visit_seq<TSeq>(self, mut seq: TSeq) -> Result<Self::Value, TSeq::Error>
            where
                TSeq: SeqAccess<'de>,
            {
                let mut parts = Vec::new();
                while let Some(part) = seq.next_element::<OpenAiTextContentPart>()? {
                    parts.push(part);
                }
                Ok(OpenAiMessageContent::Parts(parts))
            }
        }

        deserializer.deserialize_any(ContentVisitor)
    }
}
