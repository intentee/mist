use proc_macro2::TokenStream;
use quote::quote;
use syn::ItemFn;
use syn::Token;
use syn::parse::Parse;
use syn::parse::ParseStream;

use crate::model_trial_fixture::ModelTrialFixture;
use crate::model_trial_macro_error::ModelTrialMacroError;

pub struct ModelTrialAttribute {
    pub fixture: ModelTrialFixture,
}

impl Parse for ModelTrialAttribute {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        input.parse::<keyword::fixture>()?;
        input.parse::<Token![=]>()?;

        Ok(Self {
            fixture: input.parse()?,
        })
    }
}

impl ModelTrialAttribute {
    pub fn registered_trial(self, trial_function: &ItemFn) -> syn::Result<TokenStream> {
        let Self { fixture } = self;
        let is_async = trial_function.sig.asyncness.is_some();
        let trial_name = &trial_function.sig.ident;
        let trial_name_text = trial_name.to_string();
        let fixture_trial = match fixture {
            ModelTrialFixture::Checkpoint if is_async => {
                Err(ModelTrialMacroError::CheckpointTrialIsAsync)
            }
            ModelTrialFixture::Checkpoint => Ok(quote! {
                ::mist_end_to_end_check_harness::fixture_trial::FixtureTrial::Checkpoint(#trial_name)
            }),
            ModelTrialFixture::Served if !is_async => Err(ModelTrialMacroError::ServedTrialIsSync),
            ModelTrialFixture::Served => Ok(quote! {
                ::mist_end_to_end_check_harness::fixture_trial::FixtureTrial::Served(
                    |served| ::std::boxed::Box::pin(#trial_name(served))
                )
            }),
        }
        .map_err(|error| syn::Error::new_spanned(&trial_function.sig, error))?;

        Ok(quote! {
            #trial_function
            ::inventory::submit! {
                ::mist_end_to_end_check_harness::model_trial::ModelTrial {
                    trial_name: #trial_name_text,
                    fixture_trial: #fixture_trial,
                }
            }
        })
    }
}

mod keyword {
    syn::custom_keyword!(fixture);
}
