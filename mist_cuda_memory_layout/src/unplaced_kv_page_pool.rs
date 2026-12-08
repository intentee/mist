use std::num::NonZeroU32;
use std::num::NonZeroU64;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct UnplacedKvPagePool {
    pub bytes_per_kv_page: NonZeroU64,
    pub tokens_per_kv_page: NonZeroU32,
}
