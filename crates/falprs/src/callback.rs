//! Event callbacks of FRS and LPRS: a JSON body posted to the URL configured for a video stream.

use std::time::Duration;

use serde_json::Value;

/// Posts the JSON callback and returns the receiver's HTTP status.
pub async fn post_json(http: &reqwest::Client, url: &str, body: &Value, timeout: Duration) -> reqwest::Result<reqwest::StatusCode> {
    let response = http
        .post(url)
        .header(reqwest::header::CONTENT_TYPE, "application/json")
        .body(body.to_string())
        .timeout(timeout)
        .send()
        .await?;
    Ok(response.status())
}
