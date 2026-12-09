use mist_decision_request::decision_request::DecisionRequest;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LabelledDecisionRequest {
    pub request: DecisionRequest,
    pub expected_option_index_of_each_question: Vec<usize>,
}
