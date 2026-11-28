#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AssignedSequencePages {
    pub kv_page_table_length: usize,
    pub recurrent_state_pages: Vec<u32>,
}
