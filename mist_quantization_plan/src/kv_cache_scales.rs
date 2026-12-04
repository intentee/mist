#[derive(Clone, Debug, Eq, PartialEq)]
pub enum KvCacheScales {
    Absent,
    Static {
        key_scale_tensor_name: String,
        value_scale_tensor_name: String,
    },
}
