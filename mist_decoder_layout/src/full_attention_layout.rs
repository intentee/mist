use crate::projection_layout::ProjectionLayout;
use crate::rms_norm_layout::RmsNormLayout;

#[derive(Clone, Debug, PartialEq)]
pub struct FullAttentionLayout {
    pub query_projection: ProjectionLayout,
    pub key_projection: ProjectionLayout,
    pub value_projection: ProjectionLayout,
    pub output_projection: ProjectionLayout,
    pub query_norm: RmsNormLayout,
    pub key_norm: RmsNormLayout,
}

impl FullAttentionLayout {
    #[must_use]
    pub fn map_projections(
        self,
        map_projection: &mut impl FnMut(ProjectionLayout) -> ProjectionLayout,
    ) -> Self {
        let Self {
            query_projection,
            key_projection,
            value_projection,
            output_projection,
            query_norm,
            key_norm,
        } = self;

        Self {
            query_projection: map_projection(query_projection),
            key_projection: map_projection(key_projection),
            value_projection: map_projection(value_projection),
            output_projection: map_projection(output_projection),
            query_norm,
            key_norm,
        }
    }
}
