#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Qwen4LayerKind {
    LinearAttention,
    SparseFullAttention,
}

impl Qwen4LayerKind {
    #[must_use]
    pub const fn at_layer_index(layer_index: usize) -> Self {
        if layer_index % 4 == 3 {
            Self::SparseFullAttention
        } else {
            Self::LinearAttention
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Qwen4LayerKind;

    #[test]
    fn every_fourth_layer_is_sparse_full_attention() {
        assert_eq!(
            [0, 1, 2, 3, 4, 7, 39].map(Qwen4LayerKind::at_layer_index),
            [
                Qwen4LayerKind::LinearAttention,
                Qwen4LayerKind::LinearAttention,
                Qwen4LayerKind::LinearAttention,
                Qwen4LayerKind::SparseFullAttention,
                Qwen4LayerKind::LinearAttention,
                Qwen4LayerKind::SparseFullAttention,
                Qwen4LayerKind::SparseFullAttention,
            ]
        );
    }
}
