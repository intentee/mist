use crate::pickle_dict_entry::PickleDictEntry;
use crate::pickle_global::PickleGlobal;
use crate::torch_storage::TorchStorage;
use crate::torch_tensor::TorchTensor;

#[derive(Clone, Debug, PartialEq)]
pub enum PickleValue {
    Bool(bool),
    OrderedDictWithState {
        entries: Vec<PickleDictEntry<Self>>,
        state: Vec<PickleDictEntry<Self>>,
    },
    Dict(Vec<PickleDictEntry<Self>>),
    Float(f64),
    Global(PickleGlobal),
    Int(i64),
    List(Vec<Self>),
    None,
    OrderedDict(Vec<PickleDictEntry<Self>>),
    Storage(TorchStorage),
    String(String),
    Tensor(TorchTensor),
    Tuple(Vec<Self>),
}
