use std::num::NonZeroU32;

use crate::readout_affine::ReadoutAffine;
use crate::readout_layer_norm::ReadoutLayerNorm;
use crate::readout_operation::ReadoutOperation;
use crate::readout_plane::ReadoutPlane;
use crate::readout_plane_disposition::ReadoutPlaneDisposition;

#[derive(Clone, Debug, PartialEq)]
pub struct ReadoutInstruction {
    pub operation: ReadoutOperation,
    pub disposition: ReadoutPlaneDisposition,
}

impl ReadoutInstruction {
    #[must_use]
    pub const fn input(&self) -> ReadoutPlane {
        match &self.operation {
            ReadoutOperation::Affine(ReadoutAffine { input, .. })
            | ReadoutOperation::LayerNorm(ReadoutLayerNorm { input, .. }) => *input,
        }
    }

    #[must_use]
    pub const fn output_width(&self) -> NonZeroU32 {
        match &self.operation {
            ReadoutOperation::Affine(ReadoutAffine { weight, .. })
            | ReadoutOperation::LayerNorm(ReadoutLayerNorm { weight, .. }) => weight.row_count,
        }
    }
}
