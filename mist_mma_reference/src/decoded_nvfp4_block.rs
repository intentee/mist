#[derive(Clone, Debug, PartialEq)]
pub struct DecodedNvfp4Block {
    pub element_values: Vec<f32>,
    pub scale: f32,
}
