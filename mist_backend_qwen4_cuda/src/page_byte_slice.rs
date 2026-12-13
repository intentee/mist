/// Byte range of a snapshot payload segment packed inside one unified page.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PageByteSlice {
    pub page_index: usize,
    pub offset_in_page: usize,
    pub byte_count: usize,
}
