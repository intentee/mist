use crate::fp8_e4m3_projection_weights::Fp8E4m3ProjectionWeights;
use crate::nvfp4_projection_weights::Nvfp4ProjectionWeights;
use crate::unquantized_projection_weights::UnquantizedProjectionWeights;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ProjectionWeights {
    Fp8E4m3PerOutputChannel(Fp8E4m3ProjectionWeights),
    Nvfp4(Nvfp4ProjectionWeights),
    Unquantized(UnquantizedProjectionWeights),
}

impl ProjectionWeights {
    #[must_use]
    pub fn checkpoint_name(&self) -> &str {
        match self {
            Self::Fp8E4m3PerOutputChannel(Fp8E4m3ProjectionWeights { module_name, .. })
            | Self::Nvfp4(Nvfp4ProjectionWeights { module_name, .. }) => module_name,
            Self::Unquantized(UnquantizedProjectionWeights { tensor_name, .. }) => tensor_name,
        }
    }
}
