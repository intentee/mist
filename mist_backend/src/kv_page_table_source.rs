#[derive(Clone, Debug, Eq, PartialEq)]
pub enum KvPageTableSource {
    Assigned { kv_pages: Vec<u32> },
    Resident,
}
