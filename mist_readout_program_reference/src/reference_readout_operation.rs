use mist_affine_map::affine_map::AffineMap;
use mist_vector_operations::layer_norm::LayerNorm;

#[derive(Clone, Debug, PartialEq)]
pub enum ReferenceReadoutOperation {
    Affine(AffineMap),
    LayerNorm(LayerNorm),
}
