use crate::map_tensor_names::MapTensorNames;
use crate::mixture_of_experts_layout::MixtureOfExpertsLayout;
use crate::projection_layout::ProjectionLayout;
use crate::swiglu_mlp_layout::SwigluMlpLayout;

#[derive(Clone, Debug, PartialEq)]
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

impl MapTensorNames for MlpLayout {
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        match self {
            Self::MixtureOfExperts(mixture_of_experts) => mixture_of_experts
                .with_mapped_tensor_names(map)
                .map(Self::MixtureOfExperts),
            Self::Swiglu(swiglu) => swiglu.with_mapped_tensor_names(map).map(Self::Swiglu),
        }
    }
}
