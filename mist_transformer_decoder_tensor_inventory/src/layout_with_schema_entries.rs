use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;

#[derive(Clone, Debug)]
pub struct LayoutWithSchemaEntries<TLayout> {
    pub layout: TLayout,
    pub schema_entries: Vec<TensorSchemaEntry>,
}

impl<TLayout> LayoutWithSchemaEntries<TLayout> {
    pub fn map_layout<TMappedLayout>(
        self,
        map: impl FnOnce(TLayout) -> TMappedLayout,
    ) -> LayoutWithSchemaEntries<TMappedLayout> {
        let Self {
            layout,
            schema_entries,
        } = self;

        LayoutWithSchemaEntries {
            layout: map(layout),
            schema_entries,
        }
    }
}
