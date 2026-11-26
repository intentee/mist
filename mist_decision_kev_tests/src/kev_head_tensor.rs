pub enum KevHeadTensor {
    Float {
        name: &'static str,
        shape: Vec<u16>,
        values: Vec<f32>,
    },
    IntValued {
        name: &'static str,
    },
}
