use std::num::NonZeroUsize;
use std::time::Duration;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ClosedLoopTimings {
    pub measured_duration: Duration,
    pub ascending_request_latencies: Vec<Duration>,
}

impl ClosedLoopTimings {
    #[must_use]
    pub fn of_unsorted_latencies(
        measured_duration: Duration,
        mut request_latencies: Vec<Duration>,
    ) -> Self {
        request_latencies.sort_unstable();

        Self {
            measured_duration,
            ascending_request_latencies: request_latencies,
        }
    }

    #[must_use]
    pub fn latency_at_percent(&self, percent: usize) -> Option<Duration> {
        let request_count = self.ascending_request_latencies.len();

        self.ascending_request_latencies
            .get(
                request_count
                    .saturating_mul(percent)
                    .min(request_count.saturating_mul(100).saturating_sub(1))
                    / NonZeroUsize::MIN.saturating_add(99),
            )
            .copied()
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::ClosedLoopTimings;

    #[test]
    fn latency_at_percent_is_taken_at_the_floor_of_its_rank() {
        let timings = ClosedLoopTimings::of_unsorted_latencies(
            Duration::from_secs(4),
            [4, 1, 3, 2].map(Duration::from_secs).to_vec(),
        );

        assert_eq!(
            [
                timings.latency_at_percent(50),
                timings.latency_at_percent(99)
            ],
            [Some(Duration::from_secs(3)), Some(Duration::from_secs(4))]
        );
    }
}
