pub trait MapTensorNames: Sized {
    /// # Errors
    ///
    /// Returns the error of the first tensor name the mapping rejects.
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError>;
}

impl MapTensorNames for String {
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(Self) -> Result<Self, TError>,
    ) -> Result<Self, TError> {
        map(self)
    }
}

impl<TElement: MapTensorNames> MapTensorNames for Vec<TElement> {
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        self.into_iter()
            .map(|element| element.with_mapped_tensor_names(map))
            .collect()
    }
}

impl<TContent: MapTensorNames> MapTensorNames for Box<TContent> {
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        (*self).with_mapped_tensor_names(map).map(Self::new)
    }
}
