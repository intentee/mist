use crate::projection_layout::ProjectionLayout;

pub trait TokenMixerLayout {
    fn projections(&self) -> Vec<&ProjectionLayout>;
}
