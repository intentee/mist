use mist_decision::decision_error::DecisionError;
use mist_decision::decision_request::DecisionRequest;
use mist_decision_kev::kev_error::KevError;
use mist_decision_kev_tests::tiny_kev_prompt::tiny_kev_prompt;
use mist_token_byte_table_tests::tiny_byte_level_tokenizer_path::tiny_byte_level_tokenizer_path;
use mist_tokenizer::model_tokenizer::ModelTokenizer;
use mist_tokenizer_document::tokenizer_document::TokenizerDocument;

#[test]
fn decision_request_without_questions_is_rejected() {
    assert!(matches!(
        tiny_kev_prompt().render_decision_rows(
            &ModelTokenizer::new(
                &TokenizerDocument::read(&tiny_byte_level_tokenizer_path()).unwrap()
            )
            .unwrap(),
            &DecisionRequest {
                state: "s".to_owned(),
                questions: Vec::new(),
            }
        ),
        Err(KevError::DecisionRequestInvalid(DecisionError::NoQuestions))
    ));
}
