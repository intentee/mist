use std::future::Future;
use std::pin::Pin;

use crate::mist_serve_process::MistServeProcess;

pub type ServedTrialFn =
    for<'served> fn(&'served MistServeProcess) -> Pin<Box<dyn Future<Output = ()> + 'served>>;
