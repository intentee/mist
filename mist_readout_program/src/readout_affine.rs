use std::num::NonZeroU32;

use crate::readout_bias::ReadoutBias;
use crate::readout_plane::ReadoutPlane;
use crate::readout_tensor_rows::ReadoutTensorRows;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ReadoutAffine {
    pub input: ReadoutPlane,
    pub input_width: NonZeroU32,
    pub weight: ReadoutTensorRows,
    pub bias: ReadoutBias,
}
