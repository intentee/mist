#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct CudaVersion {
    pub major: i32,
    pub minor: i32,
}

impl CudaVersion {
    #[must_use]
    /// Decodes the version `cuDriverGetVersion` reports, 1000 × major + 10 × minor.
    pub const fn from_driver_encoding(encoded: i32) -> Self {
        Self {
            major: encoded / 1000,
            minor: encoded % 1000 / 10,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::CudaVersion;

    #[test]
    fn driver_encoding_holds_a_thousand_times_the_major_and_ten_times_the_minor() {
        assert_eq!(
            CudaVersion::from_driver_encoding(9020),
            CudaVersion { major: 9, minor: 2 }
        );
    }
}
