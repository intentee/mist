use mist_decoder_layout::mlp_layout::MlpLayout;

use crate::reference_mixture_of_experts::ReferenceMixtureOfExperts;
use crate::reference_tensor_values::ReferenceTensorValues;
use crate::reference_transformer_error::ReferenceTransformerError;
use crate::swiglu_mlp::SwiGluMlp;

#[derive(Clone, Debug, PartialEq)]
pub enum ReferenceMlp {
    MixtureOfExperts(ReferenceMixtureOfExperts),
    Swiglu(SwiGluMlp),
}

impl ReferenceMlp {
    /// # Errors
    ///
    /// Returns the [`ReferenceTransformerError`] of a tensor that is missing or cannot be decompressed, or of a dimension that does not fit `usize`.
    pub fn read(
        mlp: &MlpLayout,
        tensor_values: &mut ReferenceTensorValues,
    ) -> Result<Self, ReferenceTransformerError> {
        match mlp {
            MlpLayout::MixtureOfExperts(layout) => {
                ReferenceMixtureOfExperts::read(layout, tensor_values).map(Self::MixtureOfExperts)
            }
            MlpLayout::Swiglu(layout) => SwiGluMlp::read(layout, tensor_values).map(Self::Swiglu),
        }
    }

    #[must_use]
    pub fn apply(&self, hidden: &[f64]) -> Vec<f64> {
        match self {
            Self::MixtureOfExperts(mixture_of_experts) => mixture_of_experts.apply(hidden),
            Self::Swiglu(swiglu) => swiglu.apply(hidden),
        }
    }
}
