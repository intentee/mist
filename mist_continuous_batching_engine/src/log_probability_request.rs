#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LogProbabilityRequest {
    Omitted,
    Included { top_count: usize },
}
