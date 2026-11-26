use crate::projection_layout::ProjectionLayout;

#[derive(Clone, Debug, PartialEq)]
pub struct SwigluMlpLayout {
    pub gate: ProjectionLayout,
    pub up: ProjectionLayout,
    pub down: ProjectionLayout,
}

impl SwigluMlpLayout {
    #[must_use]
    pub fn map_projections(
        self,
        map_projection: &mut impl FnMut(ProjectionLayout) -> ProjectionLayout,
    ) -> Self {
        let Self { gate, up, down } = self;

        Self {
            gate: map_projection(gate),
            up: map_projection(up),
            down: map_projection(down),
        }
    }
}
