#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuantizedWeight {
    pub code: u8,
    pub dequantized_value: f32,
}
