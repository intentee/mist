use crate::reference_kv_page_table::ReferenceKvPageTable;

#[derive(Debug)]
pub struct ReferenceStateSlot {
    pub token_ids: Vec<u32>,
    pub kv_page_table: ReferenceKvPageTable,
}
