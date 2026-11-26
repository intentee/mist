use mist_kv_memory::sequence_memory::SequenceMemory;

#[derive(Debug, Eq, PartialEq)]
#[must_use = "an admitted request holds sequence memory that must be released"]
pub struct AdmittedRequest<TRequest> {
    pub request: TRequest,
    pub sequence_memory: SequenceMemory,
}
