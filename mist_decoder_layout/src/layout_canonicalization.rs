use std::cell::RefCell;
use std::collections::BTreeMap;
use std::convert::Infallible;

use crate::decoder_layout::DecoderLayout;
use crate::map_tensor_names::MapTensorNames;

#[derive(Clone, Debug, PartialEq)]
pub struct LayoutCanonicalization {
    pub canonically_named_layout: DecoderLayout,
    pub canonical_name_of_each_tensor: BTreeMap<String, String>,
}

impl LayoutCanonicalization {
    #[must_use]
    pub fn of_layout(layout: &DecoderLayout) -> Self {
        let canonical_name_of_each_tensor = RefCell::new(BTreeMap::<String, String>::new());
        let Ok::<DecoderLayout, Infallible>(canonically_named) =
            layout.clone().with_mapped_tensor_names(&|tensor_name| {
                let known_canonical_name = canonical_name_of_each_tensor
                    .borrow()
                    .get(&tensor_name)
                    .cloned();

                Ok(known_canonical_name.unwrap_or_else(|| {
                    let canonical_name = canonical_name_of_each_tensor.borrow().len().to_string();

                    canonical_name_of_each_tensor
                        .borrow_mut()
                        .insert(tensor_name, canonical_name.clone());

                    canonical_name
                }))
            });

        Self {
            canonically_named_layout: canonically_named,
            canonical_name_of_each_tensor: canonical_name_of_each_tensor.into_inner(),
        }
    }

    #[must_use]
    pub fn tensor_name_of_each_canonical_name(&self) -> BTreeMap<&str, &str> {
        self.canonical_name_of_each_tensor
            .iter()
            .map(|(tensor_name, canonical_name)| (canonical_name.as_str(), tensor_name.as_str()))
            .collect()
    }
}
