use std::num::NonZeroU32;

use crate::dfloat11_device_matrix::Dfloat11DeviceMatrix;

#[derive(Clone, Copy, Debug)]
pub struct Dfloat11LmHeadSlice {
    pub matrix: Dfloat11DeviceMatrix,
    pub vocabulary_offset: u32,
    pub vocabulary_count: NonZeroU32,
}
