#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TinyDownloadedStatistics {
    pub input_grams: Vec<Vec<u8>>,
    pub input_key_and_value_absolute_maxima: Vec<Vec<u8>>,
}
