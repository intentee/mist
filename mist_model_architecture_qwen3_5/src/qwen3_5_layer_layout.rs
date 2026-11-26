use std::iter;
use std::num::NonZeroUsize;

use crate::qwen3_5_layer_kind::Qwen3_5LayerKind;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Qwen3_5LayerLayout {
    pub layer_count: usize,
    pub full_attention_interval: NonZeroUsize,
}

impl Qwen3_5LayerLayout {
    #[must_use]
    pub fn layer_count_of_kind(&self, layer_kind: Qwen3_5LayerKind) -> usize {
        self.layer_kinds()
            .filter(|kind| *kind == layer_kind)
            .count()
    }

    pub fn layer_kinds(&self) -> impl Iterator<Item = Qwen3_5LayerKind> {
        let interval = self.full_attention_interval.get();

        iter::repeat(())
            .flat_map(move |()| {
                (1..=interval).map(move |position| {
                    if position == interval {
                        Qwen3_5LayerKind::FullAttention
                    } else {
                        Qwen3_5LayerKind::LinearAttention
                    }
                })
            })
            .take(self.layer_count)
    }
}
