use mist_decision_clef::clef_question_kind::ClefQuestionKind;

use crate::decoded_clef_question_spans::DecodedClefQuestionSpans;

#[must_use]
pub fn decoded_spans_of_every_question_kind() -> Vec<DecodedClefQuestionSpans> {
    vec![
        DecodedClefQuestionSpans {
            kind: ClefQuestionKind::Choice,
            question_text: "Who?".to_owned(),
            option_texts: vec![
                "{\"option_id\":\"billing\"}".to_owned(),
                "{\"description\":\"parcels\",\"option_id\":\"shipping\"}".to_owned(),
            ],
            option_request_indices: vec![1, 0],
        },
        DecodedClefQuestionSpans {
            kind: ClefQuestionKind::YesOrNo,
            question_text: "angry".to_owned(),
            option_texts: vec![
                "{\"description\":\"loud\",\"option_id\":\"true\"}".to_owned(),
                "{\"description\":\"The proposition is false or the answer is no.\",\"option_id\":\"false\"}".to_owned(),
            ],
            option_request_indices: vec![1, 0],
        },
        DecodedClefQuestionSpans {
            kind: ClefQuestionKind::YesOrNo,
            question_text: "Calm?".to_owned(),
            option_texts: vec![
                "{\"description\":\"The proposition is true or the answer is yes.\",\"option_id\":\"true\"}".to_owned(),
                "{\"description\":\"tense\",\"option_id\":\"false\"}".to_owned(),
            ],
            option_request_indices: vec![1, 0],
        },
        DecodedClefQuestionSpans {
            kind: ClefQuestionKind::Score,
            question_text: "When?".to_owned(),
            option_texts: vec![
                "{\"description\":\"low\",\"option_id\":\"0\"}".to_owned(),
                "{\"description\":\"high\",\"option_id\":\"1\"}".to_owned(),
            ],
            option_request_indices: vec![0, 1],
        },
    ]
}
