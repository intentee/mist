pub struct PlannedStateSnapshot {
    pub prefix_token_count: usize,
    pub snapshot_pages: Vec<u32>,
    pub protect_from_superseding: bool,
}
