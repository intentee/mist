use crate::nvfp4_projection_weights::Nvfp4ProjectionWeights;
use crate::unquantized_projection_weights::UnquantizedProjectionWeights;

#[derive(Clone, Debug, PartialEq)]
pub enum ProjectionWeights {
    Nvfp4(Nvfp4ProjectionWeights),
    Unquantized(UnquantizedProjectionWeights),
}

impl ProjectionWeights {
    #[must_use]
    pub fn checkpoint_name(&self) -> &str {
        match self {
            Self::Nvfp4(Nvfp4ProjectionWeights { module_name }) => module_name,
            Self::Unquantized(UnquantizedProjectionWeights { tensor_name, .. }) => tensor_name,
        }
    }
}
