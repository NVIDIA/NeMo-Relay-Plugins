// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Unit tests for response-cache configuration parsing and defaults.

use serde_json::json;

use super::*;

#[test]
fn defaults_match_the_former_adaptive_section() {
    let config = ResponseCacheConfig::default();
    assert_eq!(config.ttl_seconds, 3600);
    assert_eq!(config.priority, 150);
    assert!(!config.cache_nondeterministic);
    assert_eq!(config.key_strategy, ResponseCacheKeyStrategy::ExactRequest);
    assert_eq!(config.backend.kind, "in_memory");
    assert!(config.tools.is_none());

    let tools = ToolCacheConfig::default();
    assert!(!tools.enabled);
    assert!(!tools.cache_errors);
    assert_eq!(tools.priority, 150);
}

#[test]
fn tool_cache_deserializes_explicit_error_caching_opt_in() {
    let tools: ToolCacheConfig = serde_json::from_value(json!({
        "enabled": true,
        "cache_errors": true,
    }))
    .unwrap();
    assert!(tools.enabled);
    assert!(tools.cache_errors);
}

#[test]
fn key_strategy_roundtrips_and_preserves_unknown_values() {
    let logical: ResponseCacheConfig = serde_json::from_value(json!({
        "key_strategy": "logical"
    }))
    .unwrap();
    assert_eq!(logical.key_strategy, ResponseCacheKeyStrategy::Logical);
    assert_eq!(
        serde_json::to_value(logical).unwrap()["key_strategy"],
        json!("logical")
    );

    let unsupported: ResponseCacheConfig = serde_json::from_value(json!({
        "key_strategy": "future"
    }))
    .unwrap();
    assert_eq!(
        unsupported.key_strategy,
        ResponseCacheKeyStrategy::Unknown("future".to_string())
    );
}

#[test]
fn component_config_ignores_the_sdk_executor_section() {
    let config = crate::parse_config(
        json!({"namespace": "team", "executor": {"worker_threads": 4}})
            .as_object()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(config.namespace, "team");
    assert!(crate::validate_config(json!({"namespace": "team"}).as_object().unwrap()).is_empty());
}

#[test]
fn unknown_cache_settings_are_rejected_by_parsing_and_validation() {
    for extra in [
        json!({"bogus_key": 1, "ttl_seconds": 1}),
        json!({"ttl_second": 1}),
        json!({"backend": {"bogus_key": 1}}),
        json!({"backend": {"config": {"bogus_key": 1}}}),
        json!({"backend": {"kind": "redis", "config": {"url": "redis://localhost", "bogus_key": 1}}}),
        json!({"tools": {"bogus_key": 1}}),
        json!({"tools": {"default": {"bogus_key": 1}}}),
        json!({"tools": {"classes": {"read_only": {"bogus_key": 1}}}}),
        json!({"tools": {"overrides": {"docs_*": {"bogus_key": 1}}}}),
        json!({"executor": {"bogus_key": 1}}),
    ] {
        let mut raw = extra.as_object().unwrap().clone();
        raw.insert("namespace".into(), json!("strict-config-test"));
        let error = crate::parse_config(&raw).unwrap_err();
        let key = if raw.contains_key("ttl_second") {
            "ttl_second"
        } else {
            "bogus_key"
        };
        assert!(error.contains(key), "{raw:?}: {error}");
        assert!(
            crate::validate_config(&raw).iter().any(|diagnostic| {
                diagnostic.level == nemo_relay_plugin::DiagnosticLevel::Error
                    && diagnostic.message.contains(key)
            }),
            "{raw:?}"
        );
    }
}

#[test]
fn named_tool_policies_and_backend_options_remain_supported() {
    let raw = json!({
        "namespace": "team",
        "executor": {"worker_threads": 4},
        "backend": {"kind": "redis", "config": {"url": "redis://localhost", "key_prefix": "team:"}},
        "tools": {
            "enabled": true,
            "classes": {"read_only": {"cacheable": true, "members": ["docs_*"]}},
            "overrides": {"docs_private": {"cacheable": false}}
        }
    });
    assert!(crate::parse_config(raw.as_object().unwrap()).is_ok());
    assert!(crate::validate_config(raw.as_object().unwrap()).is_empty());
}

#[test]
fn removed_legacy_skip_keys_are_rejected() {
    let error = serde_json::from_value::<ResponseCacheConfig>(json!({
        "skip_keys": ["params", "api_specific", "vendor_control"]
    }))
    .unwrap_err();
    assert!(error.to_string().contains("skip_keys"), "{error}");
}
