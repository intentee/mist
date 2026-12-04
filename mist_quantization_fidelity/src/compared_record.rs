use mist_decision::question_scores::QuestionScores;

#[derive(Clone, Debug, PartialEq)]
pub struct ComparedRecord {
    pub expected_option_index_of_each_question: Vec<usize>,
    pub reference_scores: Vec<QuestionScores>,
    pub candidate_scores: Vec<QuestionScores>,
}
