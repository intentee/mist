use crate::readout_tensor_rows::ReadoutTensorRows;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ReadoutBias {
    Rows(ReadoutTensorRows),
    Zero,
}
