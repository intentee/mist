use crate::arena_array::ArenaArray;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CudaKeyValueRegions {
    pub keys: ArenaArray,
    pub values: ArenaArray,
}
