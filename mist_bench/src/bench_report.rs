use serde_json::Value;
use serde_json::json;

use crate::closed_loop::ClosedLoop;
use crate::closed_loop_timings::ClosedLoopTimings;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BenchReport {
    pub closed_loop: ClosedLoop,
    pub timings: ClosedLoopTimings,
}

impl BenchReport {
    #[must_use]
    pub fn json(&self) -> Value {
        let output_token_count = f64::from(self.closed_loop.output_token_count.get());
        let request_rate_at_percent = |percent: usize| {
            self.timings
                .latency_at_percent(100_usize.saturating_sub(percent))
                .map(|latency| output_token_count / latency.as_secs_f64())
        };

        json!({
            "api": self.closed_loop.api.request_path(),
            "concurrency": self.closed_loop.concurrency.get(),
            "requests": self.closed_loop.request_count.get(),
            "input_tokens": self.closed_loop.prompts.input_token_count.get(),
            "output_tokens": self.closed_loop.output_token_count.get(),
            "duration_s": self.timings.duration.as_secs_f64(),
            "output_tokens_per_s": f64::from(self.closed_loop.request_count.get()) * output_token_count
                / self.timings.duration.as_secs_f64(),
            "latency_p50_s": self.timings.latency_at_percent(50).map(|latency| latency.as_secs_f64()),
            "latency_p99_s": self.timings.latency_at_percent(99).map(|latency| latency.as_secs_f64()),
            "request_rate_p50_tok_s": request_rate_at_percent(50),
            "request_rate_p01_tok_s": request_rate_at_percent(1),
        })
    }
}
