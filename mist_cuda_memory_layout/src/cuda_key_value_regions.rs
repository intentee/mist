use crate::arena_array::ArenaArray;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CudaKeyValueRegions<TCacheArray = ArenaArray> {
    pub keys: TCacheArray,
    pub values: TCacheArray,
}
