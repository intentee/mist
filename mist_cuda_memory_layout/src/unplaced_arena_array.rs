#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct UnplacedArenaArray {
    pub unit_byte_count: usize,
    pub element_byte_count: usize,
}
