use crate::readout_kind::ReadoutKind;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReadoutRequest {
    pub new_token_offset: u32,
    pub kind: ReadoutKind,
}
