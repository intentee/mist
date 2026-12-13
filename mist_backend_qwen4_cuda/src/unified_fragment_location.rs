/// Location of one contiguous GDN recurrent state fragment inside a sequence's assigned unified pages.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct UnifiedFragmentLocation {
    pub page_index: usize,
    pub offset_in_page: usize,
}
