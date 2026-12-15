use serde_json::Value;
use serde_json::json;

use crate::closed_loop::ClosedLoop;
use crate::closed_loop_timings::ClosedLoopTimings;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ClosedLoopReport {
    pub closed_loop: ClosedLoop,
    pub timings: ClosedLoopTimings,
}

impl ClosedLoopReport {
    #[must_use]
    /// Latency at the median and the 99th percentile, and the decode speed of the median request and of the slowest 1%, which the performance spec compares with vLLM.
    pub fn json(&self) -> Value {
        let requested_output_token_count =
            f64::from(self.closed_loop.requested_output_token_count.get());
        let per_request_output_tokens_per_s_at_percent = |percent: usize| {
            self.timings
                .latency_at_percent(100_usize.saturating_sub(percent))
                .map(|latency| requested_output_token_count / latency.as_secs_f64())
        };

        let duration_s = self.timings.measured_duration.as_secs_f64();
        let decision_duration_s = self.timings.decision_window_duration.as_secs_f64();
        let decision_count = self.timings.ascending_decision_latencies.len();
        let decision_count_f64 = f64::from(u32::try_from(decision_count).unwrap_or(u32::MAX));

        json!({
            "api": self.closed_loop.api.request_path(),
            "concurrency": self.closed_loop.concurrency.get(),
            "measured_request_count": self.closed_loop.measured_request_count.get(),
            "input_tokens_per_request": self.closed_loop.prompts.prompt_token_count.get(),
            "output_tokens_per_request": self.closed_loop.requested_output_token_count.get(),
            "measured_duration_s": duration_s,
            "output_tokens_per_s": f64::from(self.closed_loop.measured_request_count.get()) * requested_output_token_count
                / duration_s,
            "requests_per_s": f64::from(self.closed_loop.measured_request_count.get()) / duration_s,
            "latency_p50_s": self.timings.latency_at_percent(50).map(|latency| latency.as_secs_f64()),
            "latency_p99_s": self.timings.latency_at_percent(99).map(|latency| latency.as_secs_f64()),
            "ttft_p50_s": self.timings.time_to_first_token_at_percent(50).map(|latency| latency.as_secs_f64()),
            "ttft_p99_s": self.timings.time_to_first_token_at_percent(99).map(|latency| latency.as_secs_f64()),
            "itl_p50_s": self.timings.inter_token_latency_at_percent(50).map(|latency| latency.as_secs_f64()),
            "itl_p99_s": self.timings.inter_token_latency_at_percent(99).map(|latency| latency.as_secs_f64()),
            "per_request_output_tokens_per_s_p50": per_request_output_tokens_per_s_at_percent(50),
            "per_request_output_tokens_per_s_p1": per_request_output_tokens_per_s_at_percent(1),
            "completed_decision_request_count": decision_count,
            "decision_requests_per_s": decision_count_f64 / decision_duration_s,
            "decision_latency_p50_s": self.timings.decision_latency_at_percent(50).map(|latency| latency.as_secs_f64()),
            "decision_latency_p99_s": self.timings.decision_latency_at_percent(99).map(|latency| latency.as_secs_f64()),
        })
    }
}
