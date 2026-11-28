#[derive(Clone, Debug, PartialEq)]
pub struct Fp8E4m3QuantizedRows {
    pub codes: Vec<u8>,
    pub token_scales: Vec<f32>,
}
