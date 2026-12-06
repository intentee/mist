use crate::map_tensor_names::MapTensorNames;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum KvCacheScaleTensors {
    Absent,
    Static {
        key_scale_tensor_name: String,
        value_scale_tensor_name: String,
    },
}

impl MapTensorNames for KvCacheScaleTensors {
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        match self {
            Self::Absent => Ok(Self::Absent),
            Self::Static {
                key_scale_tensor_name,
                value_scale_tensor_name,
            } => key_scale_tensor_name
                .with_mapped_tensor_names(map)
                .and_then(|key_scale_tensor_name| {
                    value_scale_tensor_name.with_mapped_tensor_names(map).map(
                        |value_scale_tensor_name| Self::Static {
                            key_scale_tensor_name,
                            value_scale_tensor_name,
                        },
                    )
                }),
        }
    }
}
