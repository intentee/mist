use crate::labelled_decision_request::LabelledDecisionRequest;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum KevSuiteRequest {
    Expressible(LabelledDecisionRequest),
    HoldsNonText,
}
