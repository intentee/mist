use std::num::NonZeroU16;
use std::num::NonZeroUsize;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct KevPointerHeadLayout {
    pub record_directory: &'static str,
    pub hidden_dimension: NonZeroUsize,
    pub pointer_dimension: NonZeroU16,
    pub ignored_entry_keys: &'static [&'static str],
}
