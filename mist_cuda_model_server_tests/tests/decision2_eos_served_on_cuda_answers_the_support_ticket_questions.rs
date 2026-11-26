use mist_cuda_model_server_tests::most_probable_option_indices::most_probable_option_indices;
use mist_cuda_model_server_tests::served_model::ServedModel;
use mist_cuda_model_server_tests::support_ticket_decision_request::support_ticket_decision_request;
use mist_http_test_client::socket_json_response::SocketJsonResponse;
use mist_model_variant::model_variant::ModelVariant;
use mist_model_variant_decision2_eos_0_8b::decision2_eos0_8b::Decision2Eos0_8b;

#[tokio::test]
async fn decision2_eos_served_on_cuda_answers_the_support_ticket_questions() {
    let served_model = ServedModel::start_published(Decision2Eos0_8b::default().served_model_id())
        .await
        .unwrap();
    let decision = SocketJsonResponse::post(
        served_model.address,
        "/v1/decide",
        &support_ticket_decision_request(),
    )
    .await
    .unwrap();

    served_model.shut_down().await.unwrap();

    assert_eq!(
        most_probable_option_indices(&decision.body),
        Some(vec![0, 1, 2])
    );
}
