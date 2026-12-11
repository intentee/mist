use crate::mixture_of_experts_layout::MixtureOfExpertsLayout;
use crate::projection_layout::ProjectionLayout;
use crate::swiglu_mlp_layout::SwigluMlpLayout;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum MlpLayout {
    MixtureOfExperts(MixtureOfExpertsLayout),
    Swiglu(SwigluMlpLayout),
}

impl MlpLayout {
    #[must_use]
    pub fn projections(&self) -> Vec<&ProjectionLayout> {
        match self {
            Self::MixtureOfExperts(layout) => layout.projections(),
            Self::Swiglu(layout) => layout.projections(),
        }
    }
}
