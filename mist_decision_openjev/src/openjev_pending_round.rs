use std::collections::BTreeMap;

use mist_decision::question_scores::QuestionScores;

use crate::openjev_row::OpenJevRow;

#[derive(Clone, Debug, PartialEq)]
pub struct OpenJevPendingRound {
    pub rows: Vec<OpenJevRow>,
    pub scored_questions: BTreeMap<usize, QuestionScores>,
}
