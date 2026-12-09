use std::time::Duration;

pub enum TrialOutcome {
    OverTimeLimit,
    Panicked { elapsed: Duration },
    Passed { elapsed: Duration },
}
