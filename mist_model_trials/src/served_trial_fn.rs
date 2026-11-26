use std::future::Future;
use std::pin::Pin;

use crate::served_mist_process::ServedMistProcess;

pub type ServedTrialFn =
    for<'served> fn(&'served ServedMistProcess) -> Pin<Box<dyn Future<Output = ()> + 'served>>;
