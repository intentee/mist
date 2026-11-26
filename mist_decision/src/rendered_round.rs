use mist_decision_rows::decision_rows_request::DecisionRowsRequest;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RenderedRound<TPendingRound> {
    pub rows_request: DecisionRowsRequest,
    pub pending_round: TPendingRound,
}
