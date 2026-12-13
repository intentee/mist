/// Byte offsets of one QSA layer's keys, values, and compressed keys within a unified page.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct QsaLayerPageOffsets {
    pub keys: usize,
    pub values: usize,
    pub compressed_keys: usize,
}
