use mist_readout_program::readout_plane::ReadoutPlane;
use mist_readout_program::readout_plane_disposition::ReadoutPlaneDisposition;

use crate::reference_readout_operation::ReferenceReadoutOperation;

#[derive(Clone, Debug, PartialEq)]
pub struct ReferenceReadoutInstruction {
    pub input: ReadoutPlane,
    pub operation: ReferenceReadoutOperation,
    pub disposition: ReadoutPlaneDisposition,
}
