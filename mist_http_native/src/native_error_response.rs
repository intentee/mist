use axum::Json;
use axum::http::StatusCode;
use axum::response::IntoResponse;
use axum::response::Response;
use serde_json::json;

pub struct NativeErrorResponse {
    pub status_code: StatusCode,
    pub kind: &'static str,
    pub message: String,
}

impl IntoResponse for NativeErrorResponse {
    fn into_response(self) -> Response {
        (
            self.status_code,
            Json(json!({
                "error": {
                    "kind": self.kind,
                    "message": self.message,
                }
            })),
        )
            .into_response()
    }
}
