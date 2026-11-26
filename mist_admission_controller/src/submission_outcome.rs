use crate::admitted_request::AdmittedRequest;

#[derive(Debug, Eq, PartialEq)]
#[must_use = "an admitted request holds a reservation that must be finished"]
pub enum SubmissionOutcome<TRequest> {
    Admitted(AdmittedRequest<TRequest>),
    Queued,
}
