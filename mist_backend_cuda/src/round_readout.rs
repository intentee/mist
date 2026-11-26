use crate::readout_key::ReadoutKey;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RoundReadout {
    pub key: ReadoutKey,
    pub round_row: u32,
}
