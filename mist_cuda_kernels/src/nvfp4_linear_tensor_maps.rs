use crate::nvfp4_operand_tensor_maps::Nvfp4OperandTensorMaps;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Nvfp4LinearTensorMaps {
    pub input: Nvfp4OperandTensorMaps,
    pub weight: Nvfp4OperandTensorMaps,
}
