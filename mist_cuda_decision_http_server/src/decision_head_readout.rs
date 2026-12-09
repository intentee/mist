use mist_decision_head_program_ir::readout_program::ReadoutProgram;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;

pub enum DecisionHeadReadout {
    FinalHiddenStates,
    LastTokenLogits,
    Program {
        readout_program: ReadoutProgram,
        head_checkpoint: ValidatedSafetensorsCheckpoint,
    },
}
