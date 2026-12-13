/// Binding of a sequence slot's GDN fragment table to its assigned unified recurrent state pages.
#[derive(Clone, Debug)]
pub struct SlotFragmentBinding {
    pub slot: u32,
    pub recurrent_state_pages: Vec<u32>,
}
