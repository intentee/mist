use mist_decision::decision_error::DecisionError;
use mist_decision::decision_request::DecisionRequest;
use mist_decision_decision2::decision2_error::Decision2Error;
use mist_decision_decision2_tests::tiny_decision2_prompt_format::tiny_decision2_prompt_format;
use mist_token_byte_table_tests::tiny_byte_level_tokenizer_path::tiny_byte_level_tokenizer_path;
use mist_tokenizer::model_tokenizer::ModelTokenizer;
use mist_tokenizer_document::tokenizer_document::TokenizerDocument;

#[test]
fn decision2_request_without_questions_is_rejected() {
    assert!(matches!(
        tiny_decision2_prompt_format().render_decision_rows(
            &ModelTokenizer::new(
                &TokenizerDocument::read(&tiny_byte_level_tokenizer_path()).unwrap()
            )
            .unwrap(),
            &DecisionRequest {
                state: "s".to_owned(),
                questions: Vec::new(),
            }
        ),
        Err(Decision2Error::DecisionRequestInvalid(
            DecisionError::NoQuestions
        ))
    ));
}
