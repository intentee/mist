use std::num::NonZeroU32;

use mist_dense_float_dtype::dense_float_dtype::DenseFloatDtype;

use crate::attention_layout::AttentionLayout;
use crate::decoder_stack_layout::DecoderStackLayout;
use crate::embedding_layout::EmbeddingLayout;
use crate::lm_head_layout::LmHeadLayout;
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
