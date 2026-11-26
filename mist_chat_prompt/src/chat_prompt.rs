use mist_tokenizer::model_tokenizer::ModelTokenizer;

use crate::chat_marker::ChatMarker;
use crate::chat_marker_token_ids::ChatMarkerTokenIds;
use crate::chat_prompt_error::ChatPromptError;
use crate::chat_segment::ChatSegment;

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ChatPrompt {
    segments: Vec<ChatSegment>,
}

impl ChatPrompt {
    /// # Errors
    ///
    /// Returns [`ChatPromptError::MarkerNotInVocabulary`] or [`ChatPromptError::TextNotTokenizable`] when the vocabulary lacks a marker of the prompt or the tokenizer cannot produce the tokens of a text segment.
    pub fn encode(
        &self,
        tokenizer: &ModelTokenizer,
        marker_token_ids: &ChatMarkerTokenIds,
    ) -> Result<Vec<u32>, ChatPromptError> {
        self.segments
            .iter()
            .map(|segment| match segment {
                ChatSegment::Marker(marker) => marker_token_ids
                    .token_id_of(*marker)
                    .map(|token_id| vec![token_id]),
                ChatSegment::Text(text) => tokenizer
                    .encode(text)
                    .map_err(ChatPromptError::TextNotTokenizable),
            })
            .collect::<Result<Vec<Vec<u32>>, ChatPromptError>>()
            .map(|token_ids| token_ids.concat())
    }

    pub fn push_marker(&mut self, marker: ChatMarker) {
        self.segments.push(ChatSegment::Marker(marker));
    }

    pub fn push_text(&mut self, text: &str) {
        if let Some(ChatSegment::Text(previous)) = self.segments.last_mut() {
            previous.push_str(text);
        } else {
            self.segments.push(ChatSegment::Text(text.to_owned()));
        }
    }
}

#[cfg(test)]
mod tests {
    use mist_token_byte_table_tests::tiny_tokenizer_path::tiny_tokenizer_path;
    use mist_tokenizer::model_tokenizer::ModelTokenizer;
    use mist_tokenizer_json::tokenizer_json::TokenizerJson;

    use super::ChatPrompt;
    use crate::chat_marker::ChatMarker;
    use crate::chat_marker_token_ids::ChatMarkerTokenIds;
    use crate::chat_prompt_error::ChatPromptError;

    #[test]
    fn prompt_with_a_marker_the_vocabulary_lacks_is_rejected() {
        let tokenizer =
            ModelTokenizer::new(&TokenizerJson::read(&tiny_tokenizer_path()).unwrap()).unwrap();
        let mut prompt = ChatPrompt::default();

        prompt.push_marker(ChatMarker::ToolResponseStart);

        assert!(matches!(
            prompt.encode(&tokenizer, &ChatMarkerTokenIds::new(&tokenizer)),
            Err(ChatPromptError::MarkerNotInVocabulary {
                marker: ChatMarker::ToolResponseStart
            })
        ));
    }
}
