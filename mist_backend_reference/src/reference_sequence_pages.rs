#[derive(Debug)]
pub enum ReferenceSequencePages {
    NotAssigned,
    Assigned {
        kv_pages: Vec<u32>,
        recurrent_state_pages: Vec<u32>,
    },
}
