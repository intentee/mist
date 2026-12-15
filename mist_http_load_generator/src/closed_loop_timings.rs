use std::num::NonZeroUsize;
use std::time::Duration;

use crate::request_timing::RequestTiming;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ClosedLoopTimings {
    pub measured_duration: Duration,
    pub decision_window_duration: Duration,
    pub ascending_request_latencies: Vec<Duration>,
    pub ascending_time_to_first_token: Vec<Duration>,
    pub ascending_inter_token_latencies: Vec<Duration>,
    pub ascending_decision_latencies: Vec<Duration>,
}

impl ClosedLoopTimings {
    #[must_use]
    pub fn of_request_timings(
        measured_duration: Duration,
        decision_window_duration: Duration,
        request_timings: Vec<RequestTiming>,
        mut decision_latencies: Vec<Duration>,
    ) -> Self {
        let mut request_latencies = Vec::with_capacity(request_timings.len());
        let mut time_to_first_token = Vec::new();
        let mut inter_token_latencies = Vec::new();
        for RequestTiming {
            total_latency,
            time_to_first_token: ttft,
            inter_token_latencies: itls,
        } in request_timings
        {
            request_latencies.push(total_latency);
            time_to_first_token.extend(ttft);
            inter_token_latencies.extend(itls);
        }
        request_latencies.sort_unstable();
        time_to_first_token.sort_unstable();
        inter_token_latencies.sort_unstable();
        decision_latencies.sort_unstable();

        Self {
            measured_duration,
            decision_window_duration,
            ascending_request_latencies: request_latencies,
            ascending_time_to_first_token: time_to_first_token,
            ascending_inter_token_latencies: inter_token_latencies,
            ascending_decision_latencies: decision_latencies,
        }
    }

    #[must_use]
    pub fn decision_latency_at_percent(&self, percent: usize) -> Option<Duration> {
        Self::percentile_at(&self.ascending_decision_latencies, percent)
    }

    #[must_use]
    pub fn inter_token_latency_at_percent(&self, percent: usize) -> Option<Duration> {
        Self::percentile_at(&self.ascending_inter_token_latencies, percent)
    }

    #[must_use]
    pub fn latency_at_percent(&self, percent: usize) -> Option<Duration> {
        Self::percentile_at(&self.ascending_request_latencies, percent)
    }

    #[must_use]
    pub fn time_to_first_token_at_percent(&self, percent: usize) -> Option<Duration> {
        Self::percentile_at(&self.ascending_time_to_first_token, percent)
    }

    fn percentile_at(ascending: &[Duration], percent: usize) -> Option<Duration> {
        let count = ascending.len();

        ascending
            .get(
                count
                    .saturating_mul(percent)
                    .min(count.saturating_mul(100).saturating_sub(1))
                    / NonZeroUsize::MIN.saturating_add(99),
            )
            .copied()
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::ClosedLoopTimings;
    use crate::request_timing::RequestTiming;

    #[test]
    fn latency_at_percent_is_taken_at_the_floor_of_its_rank() {
        let timings = ClosedLoopTimings::of_request_timings(
            Duration::from_secs(4),
            Duration::from_secs(4),
            [4, 1, 3, 2]
                .map(|secs| RequestTiming {
                    total_latency: Duration::from_secs(secs),
                    time_to_first_token: Some(Duration::from_millis(secs)),
                    inter_token_latencies: vec![Duration::from_millis(secs)],
                })
                .to_vec(),
            [20, 10].map(Duration::from_millis).to_vec(),
        );

        assert_eq!(
            [
                timings.latency_at_percent(50),
                timings.latency_at_percent(99),
                timings.time_to_first_token_at_percent(50),
                timings.inter_token_latency_at_percent(50),
                timings.decision_latency_at_percent(50),
            ],
            [
                Some(Duration::from_secs(3)),
                Some(Duration::from_secs(4)),
                Some(Duration::from_millis(3)),
                Some(Duration::from_millis(3)),
                Some(Duration::from_millis(20)),
            ]
        );
    }
}
