#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SamplingParameter {
    Seed,
    TopK,
    TopP,
}

impl SamplingParameter {
    #[must_use]
    pub const fn request_field_name(self) -> &'static str {
        match self {
            Self::Seed => "seed",
            Self::TopK => "top_k",
            Self::TopP => "top_p",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::SamplingParameter;

    #[test]
    fn sampling_parameters_are_named_after_their_request_fields() {
        assert_eq!(
            [
                SamplingParameter::Seed,
                SamplingParameter::TopK,
                SamplingParameter::TopP
            ]
            .map(SamplingParameter::request_field_name),
            ["seed", "top_k", "top_p"]
        );
    }
}
