mod model_trial_attribute;
mod model_trial_fixture;
mod model_trial_macro_error;

use proc_macro::TokenStream;
use syn::ItemFn;
use syn::parse_macro_input;

use crate::model_trial_attribute::ModelTrialAttribute;

#[proc_macro_attribute]
pub fn model_trial(attribute: TokenStream, item: TokenStream) -> TokenStream {
    let model_trial_attribute = parse_macro_input!(attribute as ModelTrialAttribute);
    let trial_function = parse_macro_input!(item as ItemFn);

    model_trial_attribute
        .registered_trial(&trial_function)
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}
