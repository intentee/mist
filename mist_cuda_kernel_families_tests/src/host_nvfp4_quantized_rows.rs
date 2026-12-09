#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HostNvfp4QuantizedRows {
    pub packed_code_rows: Vec<u8>,
    pub block_scale_rows: Vec<u8>,
}
