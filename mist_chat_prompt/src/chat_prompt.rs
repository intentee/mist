use mist_tokenizer::model_tokenizer::ModelTokenizer;

use crate::chat_marker::ChatMarker;
use crate::chat_prompt_error::ChatPromptError;
use crate::chat_segment::ChatSegment;

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ChatPrompt {
    segments: Vec<ChatSegment>,
}

impl ChatPrompt {
    /// # Errors
    ///
    /// Returns [`ChatPromptError::MarkerNotInVocabulary`] or [`ChatPromptError::TextNotTokenizable`] when the tokenizer cannot produce the prompt's tokens.
    pub fn encode(&self, tokenizer: &ModelTokenizer) -> Result<Vec<u32>, ChatPromptError> {
        self.segments
            .iter()
            .map(|segment| match segment {
                ChatSegment::Marker(marker) => {
                    marker.token_id(tokenizer).map(|token_id| vec![token_id])
                }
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
    use mist_tokenizer_tests::cached_qwen3_5_0_8b_tokenizer::cached_qwen3_5_0_8b_tokenizer;

    use super::ChatPrompt;
    use crate::chat_marker::ChatMarker;

    #[test]
    fn marker_encodes_to_its_single_vocabulary_id() {
        let mut prompt = ChatPrompt::default();

        prompt.push_marker(ChatMarker::MessageStart);

        assert_eq!(
            prompt
                .encode(&cached_qwen3_5_0_8b_tokenizer().unwrap())
                .unwrap(),
            [248_045]
        );
    }

    #[test]
    fn adjacent_text_pushes_encode_as_one_text() {
        let tokenizer = cached_qwen3_5_0_8b_tokenizer().unwrap();
        let mut prompt = ChatPrompt::default();

        prompt.push_text("\n");
        prompt.push_text("\n");

        assert_eq!(
            prompt.encode(&tokenizer).unwrap(),
            tokenizer.encode("\n\n").unwrap()
        );
    }
}
