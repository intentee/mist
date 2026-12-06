use std::cell::RefCell;
use std::num::NonZeroU32;

use crate::dependent_launch::DependentLaunch;
use crate::forward_pass_counts::ForwardPassCounts;
use crate::round_counts::RoundCounts;
use crate::token_product::TokenProduct;

#[derive(Clone, Debug)]
pub struct ForwardPassRoundCounts {
    counts: ForwardPassCounts,
    dependent_launch: DependentLaunch,
    token_products: RefCell<Vec<TokenProduct>>,
}

impl ForwardPassRoundCounts {
    pub(crate) fn tokens_multiplied_by(&self, multiplier: NonZeroU32) -> NonZeroU32 {
        let memoized_product = self
            .token_products
            .borrow()
            .iter()
            .find(
                |TokenProduct {
                     multiplier: known_multiplier,
                     ..
                 }| *known_multiplier == multiplier,
            )
            .map(|&TokenProduct { product, .. }| product);

        memoized_product.unwrap_or_else(|| {
            let product = self.counts.tokens.saturating_mul(multiplier);

            self.token_products.borrow_mut().push(TokenProduct {
                multiplier,
                product,
            });

            product
        })
    }
}

impl RoundCounts for ForwardPassRoundCounts {
    type Counts = ForwardPassCounts;

    fn of_counts(counts: ForwardPassCounts) -> Self {
        Self {
            counts,
            dependent_launch: DependentLaunch::of_round_tokens(counts.tokens),
            token_products: RefCell::new(Vec::new()),
        }
    }

    fn counts(&self) -> ForwardPassCounts {
        self.counts
    }

    fn dependent_launch(&self) -> DependentLaunch {
        self.dependent_launch
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use super::ForwardPassRoundCounts;
    use crate::forward_pass_counts::ForwardPassCounts;
    use crate::round_counts::RoundCounts;

    #[test]
    fn each_token_product_is_computed_once_per_multiplier() {
        let round_counts = ForwardPassRoundCounts::of_counts(ForwardPassCounts {
            tokens: NonZeroU32::new(7).unwrap(),
            sequences: NonZeroU32::MIN,
            attention_query_tiles: NonZeroU32::MIN,
            attention_key_split_thread_blocks_per_token: NonZeroU32::MIN,
            delta_rule_chunks: NonZeroU32::MIN,
            convolution_token_chunks: NonZeroU32::MIN,
        });
        let products = [3, 3, 5].map(|multiplier| {
            round_counts
                .tokens_multiplied_by(NonZeroU32::new(multiplier).unwrap())
                .get()
        });

        assert_eq!(
            [
                products.to_vec(),
                vec![u32::try_from(round_counts.token_products.borrow().len()).unwrap()]
            ],
            [vec![21, 21, 35], vec![2]]
        );
    }
}
