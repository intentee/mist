#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum QueuedRequestAdmission {
    Admitted,
    RequeuedAtFront,
}
