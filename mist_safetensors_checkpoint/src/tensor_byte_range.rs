#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TensorByteRange {
    pub offset: u64,
    pub length: u64,
}
