use std::num::NonZeroU32;

use crate::bench_api::BenchApi;

/// Configuration for concurrent `/v1/systemone` workers running alongside a completion benchmark.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ConcurrentDecisionLoad {
    pub worker_count: NonZeroU32,
    pub api: BenchApi,
}
