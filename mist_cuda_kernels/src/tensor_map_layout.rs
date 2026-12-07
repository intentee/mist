use crate::tensor_map_box::TensorMapBox;
use crate::tensor_map_global_rows::TensorMapGlobalRows;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TensorMapLayout {
    pub global: TensorMapGlobalRows,
    pub copied_box: TensorMapBox,
}
