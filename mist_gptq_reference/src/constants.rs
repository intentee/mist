/// The weight of each sample's own noise against the component all its columns share: below 1, so the columns of a sample correlate and GPTQ's error feedback has correlations to exploit.
pub const SAMPLE_NOISE_TO_SHARED_COMPONENT_RATIO: f32 = 0.3;
