use std::num::NonZeroU32;

use mist_dense_float_dtype::dense_float_dtype::DenseFloatDtype;

use crate::attention_layout::AttentionLayout;
use crate::decoder_stack_layout::DecoderStackLayout;
use crate::embedding_layout::EmbeddingLayout;
use crate::lm_head_layout::LmHeadLayout;
use crate::map_tensor_names::MapTensorNames;
use crate::projection_layout::ProjectionLayout;
use crate::rms_norm_layout::RmsNormLayout;

#[derive(Clone, Debug, PartialEq)]
pub struct DecoderLayout {
    pub embedding: EmbeddingLayout,
    pub attention: AttentionLayout,
    pub layers: DecoderStackLayout,
    pub final_norm: RmsNormLayout,
    pub lm_head: LmHeadLayout,
}

impl DecoderLayout {
    #[must_use]
    pub fn projections(&self) -> Vec<&ProjectionLayout> {
        self.layers.projections()
    }

    #[must_use]
    pub fn single_layer(
        &self,
        layer_index: usize,
        embedding_row_count: NonZeroU32,
    ) -> Option<Self> {
        self.layers.single_layer(layer_index).map(|layers| Self {
            embedding: EmbeddingLayout {
                row_count: embedding_row_count,
                dtype: DenseFloatDtype::Bf16,
                ..self.embedding.clone()
            },
            attention: self.attention,
            layers,
            final_norm: self.final_norm.clone(),
            lm_head: self.lm_head.clone(),
        })
    }
}

impl MapTensorNames for DecoderLayout {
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
                    .lm_head
                    .with_mapped_tensor_names(map)
                    .map(|lm_head| Self { lm_head, ..value })
            })
    }
}
