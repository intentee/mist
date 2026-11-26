use crate::arena_array::ArenaArray;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CudaRecurrentStateRegions {
    pub query_convolution: ArenaArray,
    pub key_convolution: ArenaArray,
    pub value_convolution: ArenaArray,
    pub delta_rule: ArenaArray,
}
