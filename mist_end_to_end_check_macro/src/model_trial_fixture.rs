use syn::parse::Parse;
use syn::parse::ParseStream;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ModelTrialFixture {
    Checkpoint,
    Served,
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
        } else {
            Err(lookahead.error())
        }
    }
}

mod keyword {
    syn::custom_keyword!(Checkpoint);
    syn::custom_keyword!(Served);
}
