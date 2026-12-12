use std::num::TryFromIntError;

use thiserror::Error;

#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum Nvfp4TokenQuantizationError {
    #[error("the NVFP4 block element count does not fit usize")]
    BlockElementCountExceedsUsize(#[source] TryFromIntError),
    #[error("a token row of {element_count} elements is not a whole number of NVFP4 blocks")]
    RowNotWholeBlocks { element_count: usize },
}
