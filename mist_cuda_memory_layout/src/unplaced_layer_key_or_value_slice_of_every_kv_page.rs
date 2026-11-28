#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct UnplacedLayerKeyOrValueSliceOfEveryKvPage {
    pub slice_byte_count: usize,
    pub byte_offset_in_kv_page: u64,
}
