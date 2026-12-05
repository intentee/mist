use axum::Router;

pub struct RouterAndEngineThread<TEngineThread> {
    pub router: Router,
    pub engine_thread: TEngineThread,
}
