use crate::arena_array::ArenaArray;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CudaRecurrentStateRegions<TCacheArray = ArenaArray> {
    pub convolution: TCacheArray,
    pub delta_rule: TCacheArray,
}
