use mist_f64_affine_layer::affine_map::AffineMap;
use mist_f64_vector_math::layer_norm::LayerNorm;

#[derive(Clone, Debug, PartialEq)]
pub enum ReferenceReadoutOperation {
    Affine(AffineMap),
    LayerNorm(LayerNorm),
}
