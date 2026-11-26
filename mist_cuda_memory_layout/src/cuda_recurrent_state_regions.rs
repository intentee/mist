use crate::arena_array::ArenaArray;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CudaRecurrentStateRegions<TCacheArray = ArenaArray> {
    pub query_convolution: TCacheArray,
    pub key_convolution: TCacheArray,
    pub value_convolution: TCacheArray,
    pub delta_rule: TCacheArray,
}
