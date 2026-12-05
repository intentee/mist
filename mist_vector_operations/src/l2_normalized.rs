use crate::dot_product::dot_product;

/// `torch.nn.functional.normalize` with its default `eps` 1e-12, as Clef's published `joint_schema_model.py` calls it.
#[must_use]
pub fn l2_normalized(vector: &[f64]) -> Vec<f64> {
    let norm = dot_product(vector, vector).sqrt().max(1e-12);

    vector.iter().map(|value| value / norm).collect()
}
