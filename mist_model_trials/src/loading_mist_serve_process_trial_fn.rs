use std::future::Future;
use std::pin::Pin;

use crate::loading_mist_serve_process::LoadingMistServeProcess;

pub type LoadingMistServeProcessTrialFn =
    fn(LoadingMistServeProcess) -> Pin<Box<dyn Future<Output = ()> + Send>>;
