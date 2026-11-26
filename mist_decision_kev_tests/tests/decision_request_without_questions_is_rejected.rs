use mist_decision::decision_error::DecisionError;
use mist_decision::decision_request::DecisionRequest;
use mist_decision_kev::kev_error::KevError;
use mist_decision_kev_tests::tiny_kev_prompt::tiny_kev_prompt;
use mist_token_byte_table_tests::tiny_byte_level_tokenizer_path::tiny_byte_level_tokenizer_path;
use mist_tokenizer::model_tokenizer::ModelTokenizer;
use mist_tokenizer_json::tokenizer_json::TokenizerJson;

#[test]
fn decision_request_without_questions_is_rejected() {
    let tokenizer =
        ModelTokenizer::new(&TokenizerJson::read(&tiny_byte_level_tokenizer_path()).unwrap())
            .unwrap();

    assert!(matches!(
        tiny_kev_prompt(&tokenizer).unwrap().render_decision_rows(
            &tokenizer,
            &DecisionRequest {
                state: "s".to_owned(),
                questions: Vec::new(),
            }
        ),
        Err(KevError::DecisionRequestInvalid(DecisionError::NoQuestions))
    ));
}
