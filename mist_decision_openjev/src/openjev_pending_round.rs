use std::collections::BTreeMap;

use mist_decision_family_codec_trait::question_scores::QuestionScores;

use crate::openjev_question_prompt::OpenJevQuestionPrompt;
use crate::openjev_row::OpenJevRow;

#[derive(Clone, Debug, PartialEq)]
pub struct OpenJevPendingRound {
    pub rows: Vec<OpenJevRow>,
    pub question_prompts: Vec<OpenJevQuestionPrompt>,
    pub scored_questions: BTreeMap<usize, QuestionScores>,
}
