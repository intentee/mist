use serde::Serialize;
use serde::Serializer;

use crate::openai_token_usage::OpenAiTokenUsage;

/// Optional token usage field on a streamed `OpenAI` SSE chunk.
///
/// Use with `#[serde(skip_serializing_if = "OpenAiStreamUsage::is_omitted")]` so
/// [`Self::Omitted`] drops the `usage` key while [`Self::Null`] serializes `"usage": null`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OpenAiStreamUsage {
    Omitted,
    Null,
    Reported(OpenAiTokenUsage),
}

impl OpenAiStreamUsage {
    #[must_use]
    pub const fn for_intermediate_chunk(include_usage: bool) -> Self {
        if include_usage {
            Self::Null
        } else {
            Self::Omitted
        }
    }

    #[must_use]
    pub const fn is_omitted(&self) -> bool {
        matches!(self, Self::Omitted)
    }
}

impl Serialize for OpenAiStreamUsage {
    fn serialize<TSerializer>(
        &self,
        serializer: TSerializer,
    ) -> Result<TSerializer::Ok, TSerializer::Error>
    where
        TSerializer: Serializer,
    {
        match *self {
            Self::Omitted | Self::Null => serializer.serialize_none(),
            Self::Reported(usage) => usage.serialize(serializer),
        }
    }
}
