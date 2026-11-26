use serde::Serialize;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EngineReadiness {
    WarmingUp,
    Ready,
    Stopped,
}
