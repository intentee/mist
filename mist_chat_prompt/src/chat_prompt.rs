use mist_tokenizer::model_tokenizer::ModelTokenizer;

use crate::chat_marker::ChatMarker;
use crate::chat_marker_token_ids::ChatMarkerTokenIds;
use crate::chat_prompt_error::ChatPromptError;
use crate::chat_segment::ChatSegment;
use crate::chat_text_location::ChatTextLocation;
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
        self.segments
            .iter()
            .map(|segment| match segment {
                ChatSegment::FixedText(fixed_text) => fixed_text_token_ids
                    .token_ids_of(fixed_text)
                    .map(<[u32]>::to_vec),
                ChatSegment::Marker(marker) => marker_token_ids
                    .token_id_of(*marker)
                    .map(|token_id| vec![token_id]),
                ChatSegment::Text { text, location } => {
                    tokenizer
                        .encode(text)
                        .map_err(|source| ChatPromptError::TextNotTokenizable {
                            location: *location,
                            source,
                        })
                }
            })
            .collect::<Result<Vec<Vec<u32>>, ChatPromptError>>()
            .map(|token_ids| token_ids.concat())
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
            }) => {
                previous.push_str(text);
                let combined_location = match previous_location {
                    ChatTextLocation::Unattributed => location,
                    attributed => attributed,
                };
                self.segments.push(ChatSegment::Text {
                    text: previous,
                    location: combined_location,
                });
            }
            Some(ChatSegment::FixedText(previous)) => {
                self.segments.push(ChatSegment::Text {
                    text: [previous, text].concat(),
                    location,
                });
            }
            marker_or_nothing => {
                self.segments.extend(marker_or_nothing);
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
    fn text_merging_preserves_attributed_location_on_tokenization_error() {
        let tokenizer = OpenedTokenizer::open(&tiny_tokenizer_path())
            .unwrap()
            .model_tokenizer;
        let mut prompt = ChatPrompt::default();

        prompt.push_fixed_text("a");
        prompt.push_fixed_text("b");
        prompt.push_text("c");
        prompt.push_located_text("<", ChatTextLocation::MessageContent { message_index: 2 });
        prompt.push_located_text("d", ChatTextLocation::MessageContent { message_index: 3 });

        assert!(matches!(
            prompt.encode(
                &tokenizer,
                &ChatMarkerTokenIds::new(&mut MemoizingTokenizer::new(&tokenizer)),
                &FixedTextTokenIds::new(&[], &mut MemoizingTokenizer::new(&tokenizer))
            ),
            Err(ChatPromptError::TextNotTokenizable {
                location: ChatTextLocation::MessageContent { message_index: 2 },
                ..
            })
        ));
    }
}
