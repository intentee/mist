use crate::readout_affine::ReadoutAffine;
use crate::readout_layer_norm::ReadoutLayerNorm;

#[derive(Clone, Debug, PartialEq)]
pub enum ReadoutOperation {
    Affine(ReadoutAffine),
    LayerNorm(ReadoutLayerNorm),
}
