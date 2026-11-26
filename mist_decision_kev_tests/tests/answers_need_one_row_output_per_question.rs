use std::num::NonZeroU16;
use std::num::NonZeroUsize;

use mist_decision::decision_codec::DecisionCodec;
use mist_decision::decision_question::DecisionQuestion;
use mist_decision::decision_question_kind::DecisionQuestionKind;
use mist_decision::decision_request::DecisionRequest;
use mist_decision_kev::kev_decision_codec::KevDecisionCodec;
use mist_decision_kev::kev_error::KevError;
use mist_decision_kev::kev_pointer_head::KevPointerHead;
use mist_decision_kev::kev_pointer_head_layout::KevPointerHeadLayout;
use mist_decision_kev_tests::tiny_kev_head_entries::tiny_kev_head_entries;
use mist_decision_kev_tests::tiny_kev_prompt::tiny_kev_prompt;
use mist_decision_kev_tests::written_kev_head::WrittenKevHead;
use mist_token_byte_table_tests::tiny_byte_level_tokenizer_path::tiny_byte_level_tokenizer_path;
use mist_tokenizer::model_tokenizer::ModelTokenizer;
use mist_tokenizer_json::tokenizer_json::TokenizerJson;

const LAYOUT: KevPointerHeadLayout = KevPointerHeadLayout {
    record_directory: "head",
    hidden_dimension: NonZeroUsize::MIN.saturating_add(1),
    pointer_dimension: NonZeroU16::MIN.saturating_add(1),
    ignored_entry_keys: &["lora"],
};

#[test]
fn answers_need_one_row_output_per_question() {
    let head = WrittenKevHead::write(&tiny_kev_head_entries(2, 2)).unwrap();
    let tokenizer =
        ModelTokenizer::new(&TokenizerJson::read(&tiny_byte_level_tokenizer_path()).unwrap())
            .unwrap();

    assert!(matches!(
        KevDecisionCodec {
            prompt: tiny_kev_prompt(&tokenizer).unwrap(),
            pointer_head: KevPointerHead::read(&head.path, &LAYOUT).unwrap(),
            tokenizer,
        }
        .advance(
            &DecisionRequest {
                state: "s".to_owned(),
                questions: vec![DecisionQuestion {
                    name: "angry".to_owned(),
                    instructions: "Mad?".to_owned(),
                    kind: DecisionQuestionKind::YesOrNo {
                        no_description: None,
                        yes_description: None,
                    },
                }],
            },
            &(),
            &[]
        ),
        Err(KevError::RowOutputCountMismatch {
            row_output_count: 0,
            question_count: 1
        })
    ));
}
