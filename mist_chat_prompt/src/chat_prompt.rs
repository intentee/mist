use mist_tokenizer::model_tokenizer::ModelTokenizer;

use crate::chat_marker::ChatMarker;
use crate::chat_marker_token_ids::ChatMarkerTokenIds;
use crate::chat_prompt_error::ChatPromptError;
use crate::chat_segment::ChatSegment;
use crate::chat_text_location::ChatTextLocation;
use crate::encoded_chat_prompt::EncodedChatPrompt;
use crate::fixed_text_token_ids::FixedTextTokenIds;

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ChatPrompt {
    segments: Vec<ChatSegment>,
}

impl ChatPrompt {
    /// # Errors
    ///
    /// Returns [`ChatPromptError::MarkerNotInVocabulary`] or [`ChatPromptError::TextNotTokenizable`] when the vocabulary lacks a marker of the prompt or the tokenizer cannot produce the tokens of a text segment, or [`ChatPromptError::FixedTextNotEncodedAtStartup`] for a fixed text the table does not hold.
    pub fn encode(
        &self,
        tokenizer: &ModelTokenizer,
        marker_token_ids: &ChatMarkerTokenIds,
        fixed_text_token_ids: &FixedTextTokenIds,
    ) -> Result<Vec<u32>, ChatPromptError> {
        self.encode_with_prefix_boundaries(tokenizer, marker_token_ids, fixed_text_token_ids)
            .map(|EncodedChatPrompt { token_ids, .. }| token_ids)
    }

    /// Encodes all segments in a single pass, recording token counts at every marked structural prefix boundary.
    ///
    /// # Errors
    ///
    /// Returns [`ChatPromptError::MarkerNotInVocabulary`] or [`ChatPromptError::TextNotTokenizable`] when the vocabulary lacks a marker of the prompt or the tokenizer cannot produce the tokens of a text segment, or [`ChatPromptError::FixedTextNotEncodedAtStartup`] for a fixed text the table does not hold.
    pub fn encode_with_prefix_boundaries(
        &self,
        tokenizer: &ModelTokenizer,
        marker_token_ids: &ChatMarkerTokenIds,
        fixed_text_token_ids: &FixedTextTokenIds,
    ) -> Result<EncodedChatPrompt, ChatPromptError> {
        let mut token_ids = Vec::new();
        let mut prefix_boundary_token_counts = Vec::new();

        for segment in &self.segments {
            match segment {
                ChatSegment::FixedText(fixed_text) => {
                    token_ids.extend_from_slice(fixed_text_token_ids.token_ids_of(fixed_text)?);
                }
                ChatSegment::Marker(marker) => {
                    token_ids.push(marker_token_ids.token_id_of(*marker)?);
                }
                ChatSegment::PrefixBoundary => {
                    let count = token_ids.len();
                    if count > 0 && prefix_boundary_token_counts.last().copied() != Some(count) {
                        prefix_boundary_token_counts.push(count);
                    }
                }
                ChatSegment::Text { text, location } => {
                    let encoded = tokenizer.encode(text).map_err(|source| {
                        ChatPromptError::TextNotTokenizable {
                            location: *location,
                            source,
                        }
                    })?;
                    token_ids.extend_from_slice(&encoded);
                }
            }
        }

        Ok(EncodedChatPrompt {
            token_ids,
            prefix_boundary_token_counts,
        })
    }

    pub fn push_fixed_text(&mut self, fixed_text: &'static str) {
        match self.segments.pop() {
            Some(ChatSegment::Text { mut text, location }) => {
                text.push_str(fixed_text);
                self.segments.push(ChatSegment::Text { text, location });
            }
            Some(ChatSegment::FixedText(previous)) => {
                self.segments.push(ChatSegment::Text {
                    text: [previous, fixed_text].concat(),
                    location: ChatTextLocation::Unattributed,
                });
            }
            marker_or_nothing => {
                self.segments.extend(marker_or_nothing);
                self.segments.push(ChatSegment::FixedText(fixed_text));
            }
        }
    }

    pub fn push_located_text(&mut self, text: &str, location: ChatTextLocation) {
        match self.segments.pop() {
            Some(ChatSegment::Text {
                text: mut previous,
                location: previous_location,
            }) if previous_location == location
                || previous_location == ChatTextLocation::Unattributed =>
            {
                previous.push_str(text);
                self.segments.push(ChatSegment::Text {
                    text: previous,
                    location,
                });
            }
            Some(ChatSegment::FixedText(previous)) => {
                self.segments.push(ChatSegment::Text {
                    text: [previous, text].concat(),
                    location,
                });
            }
            other_or_nothing => {
                self.segments.extend(other_or_nothing);
                self.segments.push(ChatSegment::Text {
                    text: text.to_owned(),
                    location,
                });
            }
        }
    }

    pub fn push_marker(&mut self, marker: ChatMarker) {
        self.segments.push(ChatSegment::Marker(marker));
    }

    /// Marks the current position as a structural prefix boundary for KV/state snapshot caching.
    pub fn push_prefix_boundary(&mut self) {
        self.segments.push(ChatSegment::PrefixBoundary);
    }

    pub fn push_text(&mut self, text: &str) {
        self.push_located_text(text, ChatTextLocation::Unattributed);
    }
}

#[cfg(test)]
mod tests {
    use mist_tokenizer::memoizing_tokenizer::MemoizingTokenizer;
    use mist_tokenizer::opened_tokenizer::OpenedTokenizer;
    use mist_tokenizer_fixtures::tiny_tokenizer_path::tiny_tokenizer_path;

    use super::ChatPrompt;
    use crate::chat_marker::ChatMarker;
    use crate::chat_marker_lookup::ChatMarkerLookup;
    use crate::chat_marker_token_ids::ChatMarkerTokenIds;
    use crate::chat_prompt_error::ChatPromptError;
    use crate::chat_text_location::ChatTextLocation;
    use crate::fixed_text_token_ids::FixedTextTokenIds;

    #[test]
    fn prompt_with_a_marker_the_vocabulary_lacks_is_rejected() {
        let tokenizer = OpenedTokenizer::open(&tiny_tokenizer_path())
            .unwrap()
            .model_tokenizer;
        let mut prompt = ChatPrompt::default();

        prompt.push_marker(ChatMarker::ToolCallStart);

        let marker_token_ids = ChatMarkerTokenIds {
            tool_call_start: ChatMarkerLookup::NotInVocabulary,
            ..ChatMarkerTokenIds::new(&mut MemoizingTokenizer::new(&tokenizer))
        };

        assert!(matches!(
            prompt.encode(
                &tokenizer,
                &marker_token_ids,
                &FixedTextTokenIds::new(&[], &mut MemoizingTokenizer::new(&tokenizer))
            ),
            Err(ChatPromptError::MarkerNotInVocabulary {
                marker: ChatMarker::ToolCallStart
            })
        ));
    }

    #[test]
    fn distinct_attributed_locations_are_not_merged_on_tokenization_error() {
        let tokenizer = OpenedTokenizer::open(&tiny_tokenizer_path())
            .unwrap()
            .model_tokenizer;
        let mut prompt = ChatPrompt::default();

        prompt.push_fixed_text("a");
        prompt.push_fixed_text("b");
        prompt.push_text("c");
        prompt.push_located_text("d", ChatTextLocation::ToolDeclaration { tool_index: 0 });
        prompt.push_located_text("<", ChatTextLocation::ToolDeclaration { tool_index: 1 });

        assert!(matches!(
            prompt.encode(
                &tokenizer,
                &ChatMarkerTokenIds::new(&mut MemoizingTokenizer::new(&tokenizer)),
                &FixedTextTokenIds::new(&[], &mut MemoizingTokenizer::new(&tokenizer))
            ),
            Err(ChatPromptError::TextNotTokenizable {
                location: ChatTextLocation::ToolDeclaration { tool_index: 1 },
                ..
            })
        ));
    }

    #[test]
    fn encode_with_prefix_boundaries_records_structural_token_offsets_in_one_pass() {
        let tokenizer = OpenedTokenizer::open(&tiny_tokenizer_path())
            .unwrap()
            .model_tokenizer;
        let mut memoizing = MemoizingTokenizer::new(&tokenizer);
        let marker_token_ids = ChatMarkerTokenIds::new(&mut memoizing);
        let fixed_text_token_ids = FixedTextTokenIds::new(&["a", "b"], &mut memoizing);
        let mut prompt = ChatPrompt::default();

        prompt.push_prefix_boundary();
        prompt.push_fixed_text("a");
        prompt.push_prefix_boundary();
        prompt.push_prefix_boundary();
        prompt.push_fixed_text("b");
        prompt.push_prefix_boundary();
        prompt.push_text("ab");

        let encoded = prompt
            .encode_with_prefix_boundaries(&tokenizer, &marker_token_ids, &fixed_text_token_ids)
            .unwrap();
        assert_eq!(
            encoded.token_ids,
            prompt
                .encode(&tokenizer, &marker_token_ids, &fixed_text_token_ids)
                .unwrap()
        );
        assert_eq!(encoded.prefix_boundary_token_counts, vec![1, 2]);

        let mut missing_fixed = ChatPrompt::default();
        missing_fixed.push_fixed_text("unregistered");
        assert!(matches!(
            missing_fixed.encode_with_prefix_boundaries(
                &tokenizer,
                &marker_token_ids,
                &fixed_text_token_ids
            ),
            Err(ChatPromptError::FixedTextNotEncodedAtStartup {
                fixed_text: "unregistered"
            })
        ));
    }
}
