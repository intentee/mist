pub struct ListedGeometry<TGeometry> {
    pub index: usize,
    pub geometry: TGeometry,
}

impl<TGeometry: Copy> ListedGeometry<TGeometry> {
    pub fn found_or_appended(
        geometries: &mut Vec<TGeometry>,
        is_geometry: impl Fn(&TGeometry) -> bool,
        new_geometry: impl FnOnce() -> TGeometry,
    ) -> Self {
        geometries
            .iter()
            .copied()
            .enumerate()
            .find(|(_, known)| is_geometry(known))
            .map_or_else(
                || {
                    let geometry = new_geometry();
                    let index = geometries.len();

                    geometries.push(geometry);

                    Self { index, geometry }
                },
                |(index, geometry)| Self { index, geometry },
            )
    }
}
