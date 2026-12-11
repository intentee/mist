use syn::parse::Parse;
use syn::parse::ParseStream;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ModelTrialFixture {
    Checkpoint,
}

impl Parse for ModelTrialFixture {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let lookahead = input.lookahead1();

        if lookahead.peek(keyword::Checkpoint) {
            input
                .parse::<keyword::Checkpoint>()
                .map(|_checkpoint| Self::Checkpoint)
        } else {
            Err(lookahead.error())
        }
    }
}

mod keyword {
    syn::custom_keyword!(Checkpoint);
}
