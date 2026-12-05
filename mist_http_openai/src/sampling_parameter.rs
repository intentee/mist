#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SamplingParameter {
    Seed,
    TopK,
    TopP,
}

impl SamplingParameter {
    #[must_use]
    pub fn request_field_names(parameters: &[Self]) -> Vec<&'static str> {
        parameters
            .iter()
            .copied()
            .map(Self::request_field_name)
            .collect()
    }

    const fn request_field_name(self) -> &'static str {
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
            SamplingParameter::request_field_names(&[
                SamplingParameter::Seed,
                SamplingParameter::TopK,
                SamplingParameter::TopP
            ]),
            ["seed", "top_k", "top_p"]
        );
    }
}
