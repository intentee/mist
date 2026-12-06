use std::cell::RefCell;
use std::collections::BTreeMap;
use std::convert::Infallible;

use mist_decoder_layout::decoder_layout::DecoderLayout;
use mist_decoder_layout::map_tensor_names::MapTensorNames;

#[derive(Clone, Debug, PartialEq)]
pub struct CanonicallyNamedLayout {
    pub layout: DecoderLayout,
    pub tensor_names_in_first_use_order: Vec<String>,
}

impl CanonicallyNamedLayout {
    #[must_use]
    pub fn of_layout(layout: &DecoderLayout) -> Self {
        let first_use_ordinals = RefCell::new(BTreeMap::<String, usize>::new());
        let tensor_names_in_first_use_order = RefCell::new(Vec::new());
        let Ok::<DecoderLayout, Infallible>(canonically_named) =
            layout.clone().with_mapped_tensor_names(&|tensor_name| {
                let known_ordinal = first_use_ordinals.borrow().get(&tensor_name).copied();
                let ordinal = known_ordinal.unwrap_or_else(|| {
                    let ordinal = first_use_ordinals.borrow().len();

                    first_use_ordinals
                        .borrow_mut()
                        .insert(tensor_name.clone(), ordinal);
                    tensor_names_in_first_use_order
                        .borrow_mut()
                        .push(tensor_name);

                    ordinal
                });

                Ok(ordinal.to_string())
            });

        Self {
            layout: canonically_named,
            tensor_names_in_first_use_order: tensor_names_in_first_use_order.into_inner(),
        }
    }
}
