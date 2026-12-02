// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::session::Session;
use crate::config::ResponseCacheConfig;
use nemo_relay_types::api::llm::LlmRequest;
use serde_json::{Value, json};

#[tokio::test]
async fn unsupported_recording_fails_closed_and_writes_diagnostics() {
    let root = tempfile::tempdir().unwrap();
    let trace = root.path().join("trace");
    let output = root.path().join("output");
    std::fs::create_dir(&trace).unwrap();
    let config = ResponseCacheConfig {
        record_replay: Some(json!({
            "mode": "record", "trace_directory": trace, "output_directory": output
        })),
        ..Default::default()
    };
    let session = Session::activate_with_diagnostics(config, vec![]);
    let request = LlmRequest {
        content: json!({"model":"m", "messages":[{"role":"user", "content":"secret"}]}),
        headers: Default::default(),
    };
    assert!(session.enter("chat", &request, false).await.is_err());
    assert_eq!(std::fs::read_dir(&trace).unwrap().count(), 0);
    let activation = std::fs::read_dir(&output)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .find(|path| {
            path.file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("activation.")
        })
        .unwrap();
    let value: Value = serde_json::from_slice(&std::fs::read(activation).unwrap()).unwrap();
    assert_eq!(value["fail_closed_reason"], "config_invalid");
    assert!(
        value["diagnostic_codes"]
            .as_array()
            .unwrap()
            .contains(&json!("response_cache.record_replay_platform_unsupported"))
    );
}
