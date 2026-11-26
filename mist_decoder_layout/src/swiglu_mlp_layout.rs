use crate::projection_layout::ProjectionLayout;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SwigluMlpLayout {
    pub gate: ProjectionLayout,
    pub up: ProjectionLayout,
    pub down: ProjectionLayout,
}
