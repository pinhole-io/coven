//! Live model catalog discovery, reasoning-level lookup, and SuperGlue gateway credentials.

use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use coven_tools::sanitize_error_message;
use serde_json::Value;
use superglue::http::HttpClient;
use superglue::providers::ProviderCredentials;

/// Default model identifier aligned with `harn`.
pub const DEFAULT_MODEL: &str = "openai:gpt-6-luna";

/// Default reasoning effort level.
pub const DEFAULT_THINKING: &str = "none";

/// Maximum number of model ids returned by one catalog fetch.
pub const MAX_CATALOG_MODELS: usize = 512;

const DEFAULT_GATEWAY_MODELS_URL: &str = "https://gateway.myharn.sh/v1/models";
const DEFAULT_OPENAI_BASE_URL: &str = "https://api.openai.com";
const DEFAULT_OPENROUTER_MODELS_URL: &str = "https://openrouter.ai/api/v1/models";
const GATEWAY_KEY_ENV: &str = "SUPERGLUE_GATEWAY_KEY";
const GATEWAY_MODELS_URL_ENV: &str = "SUPERGLUE_GATEWAY_MODELS_URL";
const GATEWAY_ORIGIN_URL_ENV: &str = "SUPERGLUE_GATEWAY_ORIGIN_URL";
const GATEWAY_URL_ENV: &str = "SUPERGLUE_GATEWAY_URL";
const MAX_MODEL_LEN: usize = 256;
const MAX_CACHE_ENTRIES: usize = 16;
const CATALOG_CACHE_TTL: Duration = Duration::from_secs(30);
const CATALOG_FETCH_TIMEOUT: Duration = Duration::from_secs(5);

const FALLBACK_THINKING_LEVELS: &[&str] =
    &["none", "minimal", "low", "medium", "high", "xhigh", "max"];

/// Returns `true` when `url` is HTTPS or loopback HTTP without whitespace, control chars, or `@`.
#[must_use]
pub fn allowed_gateway_url(url: &str) -> bool {
    if url.is_empty()
        || url.chars().any(|ch| ch.is_control() || ch.is_whitespace())
        || url.contains('@')
    {
        return false;
    }
    if url.starts_with("https://") {
        return true;
    }
    let Some(rest) = url.strip_prefix("http://") else {
        return false;
    };
    let host = rest.split(['/', '?', '#']).next().unwrap_or("");
    host == "localhost"
        || host.starts_with("localhost:")
        || host == "127.0.0.1"
        || host.starts_with("127.0.0.1:")
        || host == "[::1]"
        || host.starts_with("[::1]:")
}

/// Returns the SuperGlue gateway base URL and key when both `SUPERGLUE_GATEWAY_URL` and
/// `SUPERGLUE_GATEWAY_KEY` are configured and pass URL validation.
#[must_use]
pub fn gateway_route_from_env() -> Option<(String, String)> {
    let url = env_non_empty(GATEWAY_URL_ENV)?;
    let key = env_non_empty(GATEWAY_KEY_ENV)?;
    if !allowed_gateway_url(&url) {
        tracing::warn!("ignoring invalid SUPERGLUE_GATEWAY_URL");
        return None;
    }
    Some((url, key))
}

/// Loads provider credentials from the environment and enables SuperGlue gateway routing
/// when both `SUPERGLUE_GATEWAY_URL` and `SUPERGLUE_GATEWAY_KEY` are set.
#[must_use]
pub fn provider_credentials_from_env() -> ProviderCredentials {
    let mut creds = ProviderCredentials::from_env();
    if let Some((url, key)) = gateway_route_from_env() {
        creds.set_gateway(url, key);
    }
    creds
}

/// Returns the default base URL for OpenAI-compatible model calls from the environment.
#[must_use]
pub fn default_base_url_from_env() -> String {
    if let Some((url, _)) = gateway_route_from_env() {
        return url;
    }
    if let Some(url) = env_non_empty("OPENAI_BASE_URL")
        && allowed_gateway_url(&url)
    {
        return url;
    }
    DEFAULT_OPENAI_BASE_URL.to_owned()
}

/// Returns the supported reasoning levels for `model`, delegating to SuperGlue's model table.
#[must_use]
pub fn thinking_levels_for_model(model: &str) -> Vec<String> {
    let levels = superglue::chat::reasoning::supported_reasoning_efforts(model);
    if levels.is_empty() {
        FALLBACK_THINKING_LEVELS
            .iter()
            .map(|level| (*level).to_owned())
            .collect()
    } else {
        levels.iter().map(|level| (*level).to_owned()).collect()
    }
}

/// Returns `true` when `id` is a safe, well-formed model identifier.
#[must_use]
pub fn is_valid_model_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= MAX_MODEL_LEN
        && !id.chars().any(|ch| ch.is_whitespace() || ch.is_control())
}

/// Returns `true` when `id` names an embedding model that should be excluded from chat pickers.
#[must_use]
pub fn is_embedding_model(id: &str) -> bool {
    if id
        .split_once(':')
        .is_some_and(|(_, model)| model.starts_with("embedding:"))
    {
        return true;
    }
    let model = id
        .split_once(':')
        .map_or(id, |(_, rest)| rest)
        .to_ascii_lowercase();
    model.starts_with("embedding-")
        || model.contains("-embedding-")
        || model.ends_with("-embedding")
}

/// Parses an OpenAI-compatible `{"data": [{"id": "..."}]}` payload into deduplicated,
/// non-embedding chat model ids capped at [`MAX_CATALOG_MODELS`].
pub fn parse_model_catalog_body(body: &Value) -> std::result::Result<Vec<String>, String> {
    let Some(entries) = body.get("data").and_then(Value::as_array) else {
        return Err("model catalog response missing data array".to_owned());
    };
    let mut models = Vec::new();
    for entry in entries {
        if models.len() == MAX_CATALOG_MODELS {
            break;
        }
        let Some(id) = entry.get("id").and_then(Value::as_str) else {
            continue;
        };
        if !is_valid_model_id(id) || is_embedding_model(id) || models.iter().any(|seen| seen == id)
        {
            continue;
        }
        models.push(id.to_owned());
    }
    Ok(models)
}

/// Fetches the live model catalog from the configured gateway or provider endpoint.
///
/// Results are cached per resolved endpoint URL and credential for 30 seconds.
/// Secrets are stripped from every returned error message.
pub async fn fetch_model_catalog(
    http: &HttpClient,
    override_base_url: Option<&str>,
    override_api_key: Option<&str>,
) -> std::result::Result<Vec<String>, String> {
    let (url, token, kind) = resolve_catalog_endpoint(override_base_url, override_api_key)?;
    if !allowed_gateway_url(&url) {
        return Err("model catalog URL is not allowed".to_owned());
    }
    if let Some(cached) = fresh_cached_catalog(&url, token.as_deref()) {
        return Ok(cached);
    }

    let auth_header = token.as_deref().map(|key| format!("Bearer {key}"));
    let headers: Vec<(&str, &str)> = match auth_header.as_deref() {
        Some(auth) => vec![("authorization", auth)],
        None => Vec::new(),
    };
    let request_headers = (!headers.is_empty()).then_some(headers.as_slice());

    let fetch = tokio::time::timeout(
        CATALOG_FETCH_TIMEOUT,
        http.get_with_headers(&url, request_headers),
    )
    .await
    .map_err(|_| "model catalog request timed out".to_owned())?;

    let bytes = match fetch {
        Ok(bytes) => bytes,
        Err(err) => return Err(redact_token(&err.to_string(), token.as_deref())),
    };
    let body: Value = serde_json::from_slice(&bytes)
        .map_err(|_| "model catalog returned invalid JSON".to_owned())?;
    let mut models = parse_model_catalog_body(&body)?;
    if kind == CatalogKind::OpenAi {
        models = qualify_openai_ids(models);
    }
    if !models.is_empty() {
        store_cached_catalog(&url, token.as_deref(), &models);
    }
    Ok(models)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CatalogKind {
    /// Ids already use `provider:model`.
    AsIs,
    /// OpenAI's own list returns the bare model id.
    OpenAi,
}

fn resolve_catalog_endpoint(
    override_base_url: Option<&str>,
    override_api_key: Option<&str>,
) -> std::result::Result<(String, Option<String>, CatalogKind), String> {
    if let Some(base) = override_base_url
        .map(str::trim)
        .filter(|val| !val.is_empty())
    {
        let token = override_api_key
            .map(str::trim)
            .filter(|val| !val.is_empty())
            .map(str::to_owned)
            .or_else(|| env_non_empty("OPENAI_API_KEY"))
            .or_else(|| env_non_empty(GATEWAY_KEY_ENV));
        return Ok((join_models_path(base), token, CatalogKind::AsIs));
    }

    if let Some(key) = env_non_empty(GATEWAY_KEY_ENV) {
        let url = if let Some(explicit) = env_non_empty(GATEWAY_MODELS_URL_ENV) {
            explicit
        } else if let Some(base) =
            env_non_empty(GATEWAY_ORIGIN_URL_ENV).or_else(|| env_non_empty(GATEWAY_URL_ENV))
        {
            join_models_path(&base)
        } else {
            DEFAULT_GATEWAY_MODELS_URL.to_owned()
        };
        return Ok((url, Some(key), CatalogKind::AsIs));
    }

    let openai_key = override_api_key
        .map(str::trim)
        .filter(|val| !val.is_empty())
        .map(str::to_owned)
        .or_else(|| env_non_empty("OPENAI_API_KEY"));
    if let Some(base) = env_non_empty("OPENAI_BASE_URL") {
        return Ok((join_models_path(&base), openai_key, CatalogKind::OpenAi));
    }
    if let Some(key) = openai_key {
        return Ok((
            join_models_path(DEFAULT_OPENAI_BASE_URL),
            Some(key),
            CatalogKind::OpenAi,
        ));
    }

    if let Some(key) =
        env_non_empty("OPENROUTER_API_KEY").or_else(|| env_non_empty("OPENROUTER_GATEWAY_KEY"))
    {
        return Ok((
            DEFAULT_OPENROUTER_MODELS_URL.to_owned(),
            Some(key),
            CatalogKind::AsIs,
        ));
    }

    Err("no model catalog endpoint or credentials configured".to_owned())
}

/// OpenAI list entries are `gpt-6-luna`. The desk stores `openai:gpt-6-luna`.
fn qualify_openai_ids(models: Vec<String>) -> Vec<String> {
    let mut out = Vec::with_capacity(models.len());
    for id in models {
        let id = if id.contains(':') {
            id
        } else {
            format!("openai:{id}")
        };
        if out.iter().any(|seen| seen == &id) {
            continue;
        }
        out.push(id);
    }
    out
}

fn join_models_path(base: &str) -> String {
    let base = base.trim_end_matches('/');
    if base.ends_with("/v1/models") {
        base.to_owned()
    } else if base.ends_with("/v1") {
        format!("{base}/models")
    } else {
        format!("{base}/v1/models")
    }
}

fn env_non_empty(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .map(|val| val.trim().to_owned())
        .filter(|val| !val.is_empty())
}

fn redact_token(raw: &str, token: Option<&str>) -> String {
    let stripped = match token {
        Some(secret) if !secret.is_empty() => raw.replace(secret, "[REDACTED]"),
        _ => raw.to_owned(),
    };
    sanitize_error_message(&stripped)
}

struct CachedCatalog {
    at: Instant,
    models: Vec<String>,
}

fn catalog_cache() -> &'static Mutex<HashMap<String, CachedCatalog>> {
    static CACHE: std::sync::OnceLock<Mutex<HashMap<String, CachedCatalog>>> =
        std::sync::OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn catalog_cache_key(url: &str, token: Option<&str>) -> String {
    format!("{url}\n{}", token.unwrap_or(""))
}

fn fresh_cached_catalog(url: &str, token: Option<&str>) -> Option<Vec<String>> {
    let guard = catalog_cache().lock().ok()?;
    let entry = guard.get(&catalog_cache_key(url, token))?;
    if entry.at.elapsed() > CATALOG_CACHE_TTL {
        return None;
    }
    Some(entry.models.clone())
}

fn store_cached_catalog(url: &str, token: Option<&str>, models: &[String]) {
    let key = catalog_cache_key(url, token);
    if let Ok(mut guard) = catalog_cache().lock() {
        if guard.len() >= MAX_CACHE_ENTRIES && !guard.contains_key(&key) {
            guard.clear();
        }
        guard.insert(
            key,
            CachedCatalog {
                at: Instant::now(),
                models: models.to_vec(),
            },
        );
    }
}

#[cfg(test)]
mod tests {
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
}
