pub enum OutputConstraint<TTokenConstraint> {
    Unconstrained,
    Constrained { token_constraint: TTokenConstraint },
}
