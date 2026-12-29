use serde_json::json;
use superglue::http::{ClientConfig, HttpClient};
use wiremock::matchers::{header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

use super::{
    MAX_CATALOG_MODELS, allowed_gateway_url, fetch_model_catalog, is_embedding_model,
    join_models_path, parse_model_catalog_body, qualify_openai_ids, redact_token,
    thinking_levels_for_model,
};

#[test]
fn join_models_path_appends_v1_models_once() {
    assert_eq!(
        join_models_path("https://gateway.myharn.sh/"),
        "https://gateway.myharn.sh/v1/models"
    );
    assert_eq!(
        join_models_path("https://gateway.myharn.sh/v1"),
        "https://gateway.myharn.sh/v1/models"
    );
    assert_eq!(
        join_models_path("https://gateway.myharn.sh/v1/models"),
        "https://gateway.myharn.sh/v1/models"
    );
}

#[test]
fn allowed_gateway_url_restricts_to_https_and_loopback() {
    assert!(allowed_gateway_url("https://gateway.myharn.sh/v1/models"));
    assert!(allowed_gateway_url("http://127.0.0.1:8080/v1/models"));
    assert!(allowed_gateway_url("http://localhost:11434/v1/models"));
    assert!(!allowed_gateway_url("http://169.254.169.254/v1/models"));
    assert!(!allowed_gateway_url(
        "https://user:pass@gateway.myharn.sh/v1/models"
    ));
    assert!(!allowed_gateway_url("file:///etc/passwd"));
}

#[test]
fn parse_catalog_filters_embeddings_bad_ids_and_caps() {
    let mut entries = vec![
        json!({"id": "openai:gpt-6-luna"}),
        json!({"id": "openai:text-embedding-3-small"}),
        json!({"id": "groq:embedding:bge"}),
        json!({"id": "bad id with spaces"}),
        json!({"id": "openai:gpt-6-luna"}),
    ];
    for i in 0..600 {
        entries.push(json!({"id": format!("openrouter:model-{i}")}));
    }
    let parsed = match parse_model_catalog_body(&json!({"data": entries})) {
        Ok(list) => list,
        Err(err) => panic!("{err}"),
    };
    assert_eq!(
        parsed.first().map(String::as_str),
        Some("openai:gpt-6-luna")
    );
    assert_eq!(parsed.len(), MAX_CATALOG_MODELS);
    assert!(parsed.iter().all(|id| !is_embedding_model(id)));
}

#[test]
fn openai_catalog_ids_gain_the_provider_prefix() {
    let qualified = qualify_openai_ids(vec![
        "gpt-6-luna".to_string(),
        "openai:gpt-6-luna".to_string(),
        "gpt-4o".to_string(),
    ]);
    assert_eq!(
        qualified,
        vec!["openai:gpt-6-luna".to_string(), "openai:gpt-4o".to_string()]
    );
}

#[test]
fn thinking_levels_delegate_to_superglue_table() {
    assert_eq!(
        thinking_levels_for_model("openai:gpt-6-luna"),
        vec!["none", "minimal", "low", "medium", "high", "xhigh"]
    );
    assert_eq!(
        thinking_levels_for_model("o4-mini"),
        vec!["low", "medium", "high"]
    );
    assert_eq!(
        thinking_levels_for_model("anthropic:claude-opus-4-6"),
        vec!["none", "minimal", "low", "medium", "high", "xhigh", "max"]
    );
}

#[test]
fn redact_token_strips_bearer_secret() {
    let cleaned = redact_token(
        "gateway rejected secret-gw-key-999 on /v1/models",
        Some("secret-gw-key-999"),
    );
    assert!(!cleaned.contains("secret-gw-key-999"));
}

#[tokio::test]
async fn fetch_model_catalog_reads_wiremock_and_caches() {
    let mock = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .and(header("authorization", "Bearer test-catalog-token"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "object": "list",
            "data": [
                {"id": "openai:gpt-6-luna"},
                {"id": "anthropic:claude-opus-4-6"},
                {"id": "openai:text-embedding-3-large"}
            ]
        })))
        .expect(1)
        .mount(&mock)
        .await;

    let http = match HttpClient::new(ClientConfig::default()) {
        Ok(client) => client,
        Err(err) => panic!("{err}"),
    };
    let first =
        match fetch_model_catalog(&http, Some(&mock.uri()), Some("test-catalog-token")).await {
            Ok(models) => models,
            Err(err) => panic!("{err}"),
        };
    let second =
        match fetch_model_catalog(&http, Some(&mock.uri()), Some("test-catalog-token")).await {
            Ok(models) => models,
            Err(err) => panic!("{err}"),
        };

    assert_eq!(
        first,
        vec![
            "openai:gpt-6-luna".to_owned(),
            "anthropic:claude-opus-4-6".to_owned()
        ]
    );
    assert_eq!(second, first);
}

#[tokio::test]
async fn fetch_model_catalog_does_not_reuse_cache_across_tokens() {
    let mock = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .and(header("authorization", "Bearer good-catalog-token"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "object": "list",
            "data": [{"id": "openai:gpt-6-luna"}]
        })))
        .mount(&mock)
        .await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .and(header("authorization", "Bearer bad-catalog-token"))
        .respond_with(ResponseTemplate::new(401).set_body_json(json!({
            "error": { "message": "invalid API key" }
        })))
        .mount(&mock)
        .await;

    let http = match HttpClient::new(ClientConfig::default()) {
        Ok(client) => client,
        Err(err) => panic!("{err}"),
    };
    match fetch_model_catalog(&http, Some(&mock.uri()), Some("good-catalog-token")).await {
        Ok(models) => assert_eq!(models, vec!["openai:gpt-6-luna".to_owned()]),
        Err(err) => panic!("{err}"),
    }
    match fetch_model_catalog(&http, Some(&mock.uri()), Some("bad-catalog-token")).await {
        Ok(_) => panic!("a different token must not reuse the cached catalog"),
        Err(err) => assert!(err.contains("401") || err.contains("Unauthorized")),
    }
}
