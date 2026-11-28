use mist_dtype::dtype::Dtype;

#[derive(Clone, Debug)]
pub struct ReferenceTensorBytes {
    pub dtype: &'static dyn Dtype,
    pub bytes: Vec<u8>,
}
