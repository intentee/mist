use mist_decision_head_program_ir::readout_plane::ReadoutPlane;
use mist_decision_head_program_ir::readout_plane_disposition::ReadoutPlaneDisposition;

use crate::reference_readout_operation::ReferenceReadoutOperation;

#[derive(Clone, Debug, PartialEq)]
pub struct ReferenceReadoutInstruction {
    pub input: ReadoutPlane,
    pub operation: ReferenceReadoutOperation,
    pub disposition: ReadoutPlaneDisposition,
}
