#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TensorByteSpan {
    pub start: u64,
    pub length: u64,
}
