use crate::decision_head_readout::DecisionHeadReadout;

pub struct DecisionHead<TDecisionCodec> {
    pub decision_codec: TDecisionCodec,
    pub readout: DecisionHeadReadout,
}
