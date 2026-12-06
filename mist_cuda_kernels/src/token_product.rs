use std::num::NonZeroU32;

#[derive(Clone, Copy, Debug)]
pub struct TokenProduct {
    pub multiplier: NonZeroU32,
    pub product: NonZeroU32,
}
