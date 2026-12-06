use crate::fp8_e4m3_projection_weights::Fp8E4m3ProjectionWeights;
use crate::map_tensor_names::MapTensorNames;
use crate::nvfp4_projection_weights::Nvfp4ProjectionWeights;
use crate::unquantized_projection_weights::UnquantizedProjectionWeights;

#[derive(Clone, Debug, PartialEq)]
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

impl MapTensorNames for ProjectionWeights {
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        match self {
            Self::Fp8E4m3PerOutputChannel(fp8_e4m3_per_output_channel) => {
                fp8_e4m3_per_output_channel
                    .with_mapped_tensor_names(map)
                    .map(Self::Fp8E4m3PerOutputChannel)
            }
            Self::Nvfp4(nvfp4) => nvfp4.with_mapped_tensor_names(map).map(Self::Nvfp4),
            Self::Unquantized(unquantized) => unquantized
                .with_mapped_tensor_names(map)
                .map(Self::Unquantized),
        }
    }
}
