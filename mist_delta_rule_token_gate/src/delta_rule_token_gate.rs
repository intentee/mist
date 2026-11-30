#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct DeltaRuleTokenGate {
    pub log_decay: f32,
    pub beta: f32,
}
