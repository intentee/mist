#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TorchStorage {
    pub(crate) key: String,
    pub(crate) element_count: usize,
}
