#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SequencePagesSource {
    Assigned {
        kv_pages: Vec<u32>,
        recurrent_state_pages: Vec<u32>,
    },
    Resident,
}
