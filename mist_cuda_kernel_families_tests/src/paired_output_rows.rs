#[derive(Clone, Debug)]
pub struct PairedOutputRows {
    pub fp8_e4m3_segment_rows: Vec<Vec<f64>>,
    pub bf16_rows: Vec<f64>,
}

impl PairedOutputRows {
    #[must_use]
    pub fn bit_patterns(&self) -> Vec<Vec<u64>> {
        self.fp8_e4m3_segment_rows
            .iter()
            .chain([&self.bf16_rows])
            .map(|rows| rows.iter().map(|value| value.to_bits()).collect())
            .collect()
    }
}
