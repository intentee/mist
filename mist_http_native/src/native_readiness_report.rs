use serde::Serialize;

use mist_engine_client::engine_readiness::EngineReadiness;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub struct NativeReadinessReport {
    pub readiness: EngineReadiness,
}
