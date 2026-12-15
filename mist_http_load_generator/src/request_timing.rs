use std::time::Duration;

/// Per-request latency breakdown including optional SSE TTFT and inter-token latencies.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RequestTiming {
    pub total_latency: Duration,
    pub time_to_first_token: Option<Duration>,
    pub inter_token_latencies: Vec<Duration>,
}
