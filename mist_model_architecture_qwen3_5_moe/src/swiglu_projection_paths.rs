use crate::constants::DOWN_PROJECTION_NAME;
use crate::constants::GATE_PROJECTION_NAME;
use crate::constants::UP_PROJECTION_NAME;

pub struct SwigluProjectionPaths {
    pub gate: String,
    pub up: String,
    pub down: String,
}

impl SwigluProjectionPaths {
    #[must_use]
    pub fn of_module(module_path: &str) -> Self {
        Self {
            gate: format!("{module_path}.{GATE_PROJECTION_NAME}"),
            up: format!("{module_path}.{UP_PROJECTION_NAME}"),
            down: format!("{module_path}.{DOWN_PROJECTION_NAME}"),
        }
    }
}
