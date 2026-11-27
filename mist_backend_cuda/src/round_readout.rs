use crate::readout_key::ReadoutKey;
use crate::readout_kind::ReadoutKind;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RoundReadout {
    pub key: ReadoutKey,
    pub round_row: u32,
    pub kind: ReadoutKind,
}
