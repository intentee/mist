#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Nvfp4Operand<'codes> {
    pub packed_codes: &'codes [u8],
    pub block_scale_codes: &'codes [u8],
}
