use crate::row_grid_operand_tensor_maps::RowGridOperandTensorMaps;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PairedProjectionTensorMaps {
    pub fp8_e4m3: RowGridOperandTensorMaps,
    pub bf16: RowGridOperandTensorMaps,
}
