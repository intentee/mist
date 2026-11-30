use syn::parse::Parse;
use syn::parse::ParseStream;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ModelTrialFixture {
    Checkpoint,
    Served,
    MistServeProcess,
    LoadingMistServeProcess,
}

impl Parse for ModelTrialFixture {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let lookahead = input.lookahead1();

        if lookahead.peek(keyword::Checkpoint) {
            input
                .parse::<keyword::Checkpoint>()
                .map(|_checkpoint| Self::Checkpoint)
        } else if lookahead.peek(keyword::Served) {
            input.parse::<keyword::Served>().map(|_served| Self::Served)
        } else if lookahead.peek(keyword::MistServeProcess) {
            input
                .parse::<keyword::MistServeProcess>()
                .map(|_mist_serve_process| Self::MistServeProcess)
        } else if lookahead.peek(keyword::LoadingMistServeProcess) {
            input
                .parse::<keyword::LoadingMistServeProcess>()
                .map(|_loading_mist_serve_process| Self::LoadingMistServeProcess)
        } else {
            Err(lookahead.error())
        }
    }
}

mod keyword {
    syn::custom_keyword!(Checkpoint);
    syn::custom_keyword!(Served);
    syn::custom_keyword!(MistServeProcess);
    syn::custom_keyword!(LoadingMistServeProcess);
}
