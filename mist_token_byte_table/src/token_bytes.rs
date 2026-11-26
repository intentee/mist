#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TokenBytes {
    Text { bytes: Vec<u8> },
    Control { bytes: Vec<u8> },
    Unassigned,
}
