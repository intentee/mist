use proc_macro2::TokenStream;
use quote::quote;
use syn::ItemFn;
use syn::Path;
use syn::Token;
use syn::bracketed;
use syn::parse::Parse;
use syn::parse::ParseStream;
use syn::punctuated::Punctuated;

use crate::model_trial_fixture::ModelTrialFixture;
use crate::model_trial_macro_error::ModelTrialMacroError;

pub struct ModelTrialAttribute {
    pub models: Vec<Path>,
    pub fixture: ModelTrialFixture,
}

impl Parse for ModelTrialAttribute {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let model_list;

        input.parse::<keyword::models>()?;
        input.parse::<Token![=]>()?;
        bracketed!(model_list in input);

        let models = Punctuated::<Path, Token![,]>::parse_terminated(&model_list)?;

        input.parse::<Token![,]>()?;
        input.parse::<keyword::fixture>()?;
        input.parse::<Token![=]>()?;

        Ok(Self {
            models: models.into_iter().collect(),
            fixture: input.parse()?,
        })
    }
}

impl ModelTrialAttribute {
    pub fn registered_trial(self, trial_function: &ItemFn) -> syn::Result<TokenStream> {
        let Self { models, fixture } = self;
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
            ModelTrialFixture::Served if is_async => Ok(quote! {
                ::mist_end_to_end_check_harness::fixture_trial::FixtureTrial::Served(|served_model| {
                    ::std::boxed::Box::pin(#trial_name(served_model))
                })
            }),
            ModelTrialFixture::Served => Err(ModelTrialMacroError::ServedTrialIsNotAsync),
            ModelTrialFixture::MistServeProcess if is_async => Ok(quote! {
                ::mist_end_to_end_check_harness::fixture_trial::FixtureTrial::MistServeProcess(|mist_serve_process| {
                    ::std::boxed::Box::pin(#trial_name(mist_serve_process))
                })
            }),
            ModelTrialFixture::MistServeProcess => {
                Err(ModelTrialMacroError::MistServeProcessTrialIsNotAsync)
            }
            ModelTrialFixture::LoadingMistServeProcess if is_async => Ok(quote! {
                ::mist_end_to_end_check_harness::fixture_trial::FixtureTrial::LoadingMistServeProcess(|loading_mist_serve_process| {
                    ::std::boxed::Box::pin(#trial_name(loading_mist_serve_process))
                })
            }),
            ModelTrialFixture::LoadingMistServeProcess => {
                Err(ModelTrialMacroError::LoadingMistServeProcessTrialIsNotAsync)
            }
            ModelTrialFixture::QuantizationFidelity if is_async => {
                Err(ModelTrialMacroError::QuantizationFidelityTrialIsAsync)
            }
            ModelTrialFixture::QuantizationFidelity => Ok(quote! {
                ::mist_end_to_end_check_harness::fixture_trial::FixtureTrial::QuantizationFidelity(#trial_name)
            }),
        }
        .and_then(|fixture_trial| {
            if models.is_empty() {
                Err(ModelTrialMacroError::NoModelNamed)
            } else {
                Ok(fixture_trial)
            }
        })
        .map_err(|error| syn::Error::new_spanned(&trial_function.sig, error))?;
        let registrations = models.iter().map(|model| {
            quote! {
                ::inventory::submit! {
                    ::mist_end_to_end_check_harness::model_trial::ModelTrial {
                        trial_name: #trial_name_text,
                        served_model_id: || {
                            ::mist_model_variant::model_variant::ModelVariant::served_model_id(
                                &<#model as ::core::default::Default>::default(),
                            )
                        },
                        fixture_trial: #fixture_trial,
                    }
                }
            }
        });

        Ok(quote! {
            #trial_function
            #(#registrations)*
        })
    }
}

mod keyword {
    syn::custom_keyword!(fixture);
    syn::custom_keyword!(models);
}
