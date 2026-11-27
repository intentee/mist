use crate::readout_plane::ReadoutPlane;
use crate::readout_tensor_rows::ReadoutTensorRows;

#[derive(Clone, Debug, PartialEq)]
pub struct ReadoutLayerNorm {
    pub input: ReadoutPlane,
    pub weight: ReadoutTensorRows,
    pub bias: ReadoutTensorRows,
    pub epsilon: f64,
}
