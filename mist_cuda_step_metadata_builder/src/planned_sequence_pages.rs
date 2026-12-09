#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PlannedSequencePages<'step> {
    pub kv_page_table_length: usize,
    pub recurrent_state_pages: &'step [u32],
}
