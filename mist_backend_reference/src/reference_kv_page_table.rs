#[derive(Debug)]
pub enum ReferenceKvPageTable {
    NotAssigned,
    Assigned { kv_pages: Vec<u32> },
}
