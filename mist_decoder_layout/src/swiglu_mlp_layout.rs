use crate::projection_layout::ProjectionLayout;

#[derive(Clone, Debug, PartialEq)]
pub struct SwigluMlpLayout {
    pub gate: ProjectionLayout,
    pub up: ProjectionLayout,
    pub down: ProjectionLayout,
}

impl SwigluMlpLayout {
    #[must_use]
    pub fn projections(&self) -> Vec<&ProjectionLayout> {
        vec![&self.gate, &self.up, &self.down]
    }
}
