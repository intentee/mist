use mist_decoder_layout::map_tensor_names::MapTensorNames;

use crate::cuda_decoder_stack_regions::CudaDecoderStackRegions;
use crate::cuda_embedding_regions::CudaEmbeddingRegions;
use crate::cuda_full_attention_regions::CudaFullAttentionRegions;
use crate::cuda_hybrid_stack_regions::CudaHybridStackRegions;
use crate::cuda_hybrid_token_mixer_regions::CudaHybridTokenMixerRegions;
use crate::cuda_layer_regions::CudaLayerRegions;
use crate::cuda_memory_layout::CudaMemoryLayout;
use crate::cuda_mlp_regions::CudaMlpRegions;
use crate::cuda_rms_norm_regions::CudaRmsNormRegions;
use crate::cuda_swiglu_mlp_regions::CudaSwigluMlpRegions;

impl<TLayerKeyOrValueSliceOfEveryKvPage> MapTensorNames
    for CudaDecoderStackRegions<TLayerKeyOrValueSliceOfEveryKvPage>
{
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        match self {
            Self::FullAttention(item) => {
                item.with_mapped_tensor_names(map).map(Self::FullAttention)
            }
            Self::Hybrid(item) => item.with_mapped_tensor_names(map).map(Self::Hybrid),
        }
    }
}

impl MapTensorNames for CudaEmbeddingRegions {
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        Ok(self).and_then(|value| {
            value
                .layout
                .with_mapped_tensor_names(map)
                .map(|layout| Self { layout, ..value })
        })
    }
}

impl<TLayerKeyOrValueSliceOfEveryKvPage> MapTensorNames
    for CudaFullAttentionRegions<TLayerKeyOrValueSliceOfEveryKvPage>
{
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        Ok(self).and_then(|value| {
            value
                .layout
                .with_mapped_tensor_names(map)
                .map(|layout| Self { layout, ..value })
        })
    }
}

impl<TLayerKeyOrValueSliceOfEveryKvPage> MapTensorNames
    for CudaHybridStackRegions<TLayerKeyOrValueSliceOfEveryKvPage>
{
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        Ok(self).and_then(|value| {
            value
                .layers
                .with_mapped_tensor_names(map)
                .map(|layers| Self { layers, ..value })
        })
    }
}

impl<TLayerKeyOrValueSliceOfEveryKvPage> MapTensorNames
    for CudaHybridTokenMixerRegions<TLayerKeyOrValueSliceOfEveryKvPage>
{
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        match self {
            Self::GatedDeltaNet {
                layout,
                weights,
                state_fragments,
            } => layout
                .with_mapped_tensor_names(map)
                .map(|layout| Self::GatedDeltaNet {
                    layout,
                    weights,
                    state_fragments,
                }),
            Self::GatedFullAttention {
                layout,
                input_projections,
                weights,
                cache,
            } => layout
                .with_mapped_tensor_names(map)
                .map(|layout| Self::GatedFullAttention {
                    layout,
                    input_projections,
                    weights,
                    cache,
                }),
        }
    }
}

impl<TTokenMixer: MapTensorNames> MapTensorNames for CudaLayerRegions<TTokenMixer> {
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        Ok(self)
            .and_then(|value| {
                value
                    .input_norm
                    .with_mapped_tensor_names(map)
                    .map(|input_norm| Self {
                        input_norm,
                        ..value
                    })
            })
            .and_then(|value| {
                value
                    .token_mixer
                    .with_mapped_tensor_names(map)
                    .map(|token_mixer| Self {
                        token_mixer,
                        ..value
                    })
            })
            .and_then(|value| {
                value
                    .post_attention_norm
                    .with_mapped_tensor_names(map)
                    .map(|post_attention_norm| Self {
                        post_attention_norm,
                        ..value
                    })
            })
            .and_then(|value| {
                value
                    .mlp
                    .with_mapped_tensor_names(map)
                    .map(|mlp| Self { mlp, ..value })
            })
    }
}

impl<TLayerKeyOrValueSliceOfEveryKvPage, TKvPagePool> MapTensorNames
    for CudaMemoryLayout<TLayerKeyOrValueSliceOfEveryKvPage, TKvPagePool>
{
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        Ok(self)
            .and_then(|value| {
                value
                    .embedding
                    .with_mapped_tensor_names(map)
                    .map(|embedding| Self { embedding, ..value })
            })
            .and_then(|value| {
                value
                    .layers
                    .with_mapped_tensor_names(map)
                    .map(|layers| Self { layers, ..value })
            })
            .and_then(|value| {
                value
                    .final_norm
                    .with_mapped_tensor_names(map)
                    .map(|final_norm| Self {
                        final_norm,
                        ..value
                    })
            })
            .and_then(|value| {
                value
                    .weight_uploads
                    .with_mapped_tensor_names(map)
                    .map(|weight_uploads| Self {
                        weight_uploads,
                        ..value
                    })
            })
    }
}

impl MapTensorNames for CudaMlpRegions {
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        match self {
            Self::MixtureOfExperts(item) => Ok(Self::MixtureOfExperts(item)),
            Self::Swiglu(item) => item.with_mapped_tensor_names(map).map(Self::Swiglu),
        }
    }
}

impl MapTensorNames for CudaRmsNormRegions {
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        Ok(self).and_then(|value| {
            value
                .layout
                .with_mapped_tensor_names(map)
                .map(|layout| Self { layout, ..value })
        })
    }
}

impl MapTensorNames for CudaSwigluMlpRegions {
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        Ok(self).and_then(|value| {
            value
                .layout
                .with_mapped_tensor_names(map)
                .map(|layout| Self { layout, ..value })
        })
    }
}
