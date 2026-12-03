// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Exact-match LLM response and opt-in tool-result cache for NeMo Relay.
//!
//! The plugin installs buffered and streaming LLM execution intercepts and,
//! when `tools.enabled` is set, a tool execution intercept. LLM responses and
//! tool results share one store but use disjoint keys.
//!
//! [`intercept`] holds the LLM cache decisions and streaming tee, [`key`] the
//! key derivation, [`store`] the backends, [`replay`] the streaming replay,
//! [`tool`] the tool-result cache, and [`mark`] the observability surface.

#[cfg(test)]
#[path = "../tests/unit/support.rs"]
pub(crate) mod test_support;

mod anthropic;
pub mod config;
mod error;
mod host;
mod intercept;
mod key;
mod mark;
/// Trace recording and timed replay, used in place of the cache when configured.
mod record_replay;
mod replay;
/// Storage backends. Public for integration tests; not a stable API.
#[doc(hidden)]
pub mod store;
mod tool;
mod validation;

use std::sync::Arc;

use futures::StreamExt;
use nemo_relay_plugin::{
    ConfigDiagnostic, DiagnosticLevel, Json, LlmInputStream, LlmJsonAsyncStream,
    NativeExecutorConfig, Plugin, PluginContext, PluginError,
};
use nemo_relay_types::api::runtime::{
    LlmExecutionContext, LlmExecutionFn, LlmExecutionNextFn, LlmJsonStream, LlmStreamExecutionFn,
    LlmStreamExecutionNextFn, LlmStreamInner, ToolExecutionContext, ToolExecutionFn,
    ToolExecutionNextFn,
};
use nemo_relay_types::error::FlowError;
use serde_json::Map;

pub use config::{
    BackendConfig, ResponseCacheConfig, ResponseCacheKeyStrategy, ToolCacheConfig, ToolClass,
    ToolOverride,
};
pub use error::CacheError;
pub use mark::RESPONSE_CACHE_MARK;

/// Relay plugin ID and component kind.
pub const PLUGIN_KIND: &str = "nvidia.response_cache";

/// The response-cache native plugin.
#[derive(Default)]
pub struct ResponseCachePlugin;

impl ResponseCachePlugin {
    fn diagnostic(code: &str, field: Option<&str>, message: impl Into<String>) -> ConfigDiagnostic {
        ConfigDiagnostic {
            level: DiagnosticLevel::Error,
            code: code.into(),
            component: Some(PLUGIN_KIND.into()),
            field: field.map(str::to_owned),
            message: message.into(),
        }
    }
}

/// Parses a component configuration object.
///
/// # Errors
/// Returns a message when the object does not match the configuration types.
pub fn parse_config(plugin_config: &Map<String, Json>) -> Result<ResponseCacheConfig, String> {
    let mut cache_config = plugin_config.clone();
    // The SDK consumes executor settings separately from the cache config.
    if let Some(executor) = cache_config.remove("executor")
        && let Some(executor) = executor.as_object()
    {
        reject_unknown_options(executor, &["worker_threads"], "executor")?;
    }
    let config: ResponseCacheConfig = serde_json::from_value(Json::Object(cache_config))
        .map_err(|error| format!("invalid response cache configuration: {error}"))?;
    // Backend options stay a map because each backend accepts different keys.
    let allowed: &[&str] = match config.backend.kind.as_str() {
        "in_memory" => &["max_bytes"],
        "redis" => &["url", "key_prefix"],
        _ => &[], // Semantic validation reports an unsupported backend kind.
    };
    reject_unknown_options(&config.backend.config, allowed, "backend.config")?;
    Ok(config)
}

fn reject_unknown_options(
    options: &Map<String, Json>,
    allowed: &[&str],
    field: &str,
) -> Result<(), String> {
    for key in options.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(format!(
                "invalid response cache configuration: unknown field `{field}.{key}`"
            ));
        }
    }
    Ok(())
}

/// Validates a component configuration without loading a Relay host.
#[must_use]
pub fn validate_config(plugin_config: &Map<String, Json>) -> Vec<ConfigDiagnostic> {
    ResponseCachePlugin.validate(plugin_config)
}

impl Plugin for ResponseCachePlugin {
    fn plugin_kind(&self) -> &str {
        PLUGIN_KIND
    }

    fn allows_multiple_components(&self) -> bool {
        false
    }

    fn executor_config(&self) -> Option<NativeExecutorConfig> {
        // Redis connections and the streaming tee need Tokio.
        Some(NativeExecutorConfig { worker_threads: 2 })
    }

    fn validate(&self, plugin_config: &Map<String, Json>) -> Vec<ConfigDiagnostic> {
        let mut diagnostics = Vec::new();
        match parse_config(plugin_config) {
            Ok(config) => validation::validate_response_cache_with_raw(
                &mut diagnostics,
                &config,
                Some(plugin_config),
            ),
            Err(message) => diagnostics.push(Self::diagnostic(
                "response_cache.invalid_config",
                None,
                message,
            )),
        }
        if let Err(message) = self.executor_config_for_component(plugin_config) {
            diagnostics.push(Self::diagnostic(
                "response_cache.invalid_executor",
                Some("executor.worker_threads"),
                message,
            ));
        }
        diagnostics
    }

    fn register<'a>(
        &'a self,
        plugin_config: &'a Map<String, Json>,
        context: &'a mut PluginContext<'_>,
    ) -> nemo_relay_plugin::PluginFuture<'a, ()> {
        Box::pin(async move {
            let config = parse_config(plugin_config).map_err(PluginError::InvalidConfig)?;
            host::install(Arc::new(host::RuntimeHost(context.runtime())));
            if config.record_replay.is_some() {
                return register_record_replay(context, config, plugin_config)
                    .map_err(PluginError::from);
            }
            let store = match store::build_store(&config).await {
                Ok(store) => store,
                Err(CacheError::Storage(error)) => {
                    // The cache is optional: an unreachable backend leaves calls live.
                    if let Some(host) = host::current() {
                        host.warn(
                            "response_cache_store_init_failed",
                            &format!(
                                "Response cache could not initialize its store; managed LLM and \
                                 tool calls will run live: {error}"
                            ),
                        );
                    }
                    return Ok(());
                }
                Err(error) => return Err(PluginError::InvalidConfig(error.to_string())),
            };
            register_intercepts(context, store, config).map_err(PluginError::from)
        })
    }
}

/// Installs record/replay in place of the cache as the outermost intercept, so
/// it sees every model and tool call before other intercepts.
fn register_record_replay(
    context: &mut PluginContext<'_>,
    config: ResponseCacheConfig,
    raw: &Map<String, Json>,
) -> nemo_relay_plugin::Result<()> {
    // The raw object tells an explicit `priority` from the default, which
    // record/replay forbids; validation and registration must agree.
    let mut diagnostics = Vec::new();
    validation::validate_response_cache_with_raw(&mut diagnostics, &config, Some(raw));
    let codes = diagnostics
        .into_iter()
        .map(|diagnostic| diagnostic.code)
        .filter(|code| code.starts_with("response_cache.record_replay_"))
        .collect();
    let activation = record_replay::activate(config, codes);
    let priority = record_replay::PRIORITY;
    register_llm(
        context,
        "record_replay_llm_execution",
        priority,
        activation.llm,
    )?;
    register_stream(
        context,
        "record_replay_llm_stream_execution",
        priority,
        activation.stream,
    )?;
    register_tool(
        context,
        "record_replay_tool_execution",
        priority,
        activation.tool,
    )
}

fn register_intercepts(
    context: &mut PluginContext<'_>,
    store: Arc<dyn store::CacheStore>,
    config: ResponseCacheConfig,
) -> nemo_relay_plugin::Result<()> {
    let config = Arc::new(config);
    let llm: LlmExecutionFn = {
        let (store, config) = (Arc::clone(&store), Arc::clone(&config));
        Arc::new(move |provider, request, _context, next| {
            Box::pin(intercept::run_cache(
                provider.to_string(),
                request,
                next,
                Arc::clone(&store),
                Arc::clone(&config),
            ))
        })
    };
    register_llm(
        context,
        "response_cache_llm_execution",
        config.priority,
        llm,
    )?;
    let stream: LlmStreamExecutionFn = {
        let (store, config) = (Arc::clone(&store), Arc::clone(&config));
        Arc::new(move |provider, request, _context, next| {
            Box::pin(intercept::run_cache_stream(
                provider.to_string(),
                request,
                next,
                Arc::clone(&store),
                Arc::clone(&config),
            ))
        })
    };
    register_stream(
        context,
        "response_cache_llm_stream_execution",
        config.priority,
        stream,
    )?;
    if let Some(tools) = config.tools.clone().filter(|tools| tools.enabled) {
        let tools = Arc::new(tools);
        let priority = tools.priority;
        let tool: ToolExecutionFn = Arc::new(move |context, next| {
            Box::pin(tool::run_tool_cache(
                context.tool_name().to_string(),
                context.args().clone(),
                next,
                Arc::clone(&store),
                Arc::clone(&config),
                Arc::clone(&tools),
            ))
        });
        register_tool(context, "response_cache_tool_execution", priority, tool)?;
    }
    Ok(())
}

/// A downstream stream whose close reports the upstream cleanup result.
///
/// The cache stores a streamed answer only after the upstream closes cleanly.
struct UpstreamStream(LlmInputStream);

impl futures::Stream for UpstreamStream {
    type Item = nemo_relay_types::error::Result<Json>;

    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        std::pin::Pin::new(&mut self.0)
            .poll_next(cx)
            .map(|item| item.map(|item| item.map_err(FlowError::Internal)))
    }
}

impl LlmStreamInner for UpstreamStream {
    fn close(
        self: std::pin::Pin<&mut Self>,
    ) -> std::pin::Pin<
        Box<dyn std::future::Future<Output = nemo_relay_types::error::Result<()>> + Send + '_>,
    > {
        let this = self.get_mut();
        Box::pin(async move { this.0.close().await.map_err(FlowError::Internal) })
    }
}

/// Registers an LLM execution intercept written against Relay's callback types.
fn register_llm(
    context: &mut PluginContext<'_>,
    name: &str,
    priority: i32,
    intercept: LlmExecutionFn,
) -> nemo_relay_plugin::Result<()> {
    context.register_llm_execution_intercept(name, priority, move |provider, request, _, next| {
        let next: LlmExecutionNextFn = Arc::new(move |request| {
            let next = next.clone();
            Box::pin(async move { next.call(request).await.map_err(FlowError::Internal) })
        });
        let run = intercept(&provider, request, LlmExecutionContext::default(), next);
        async move { run.await.map_err(sdk_error) }
    })
}

/// Registers an LLM stream execution intercept written against Relay's callback types.
fn register_stream(
    context: &mut PluginContext<'_>,
    name: &str,
    priority: i32,
    intercept: LlmStreamExecutionFn,
) -> nemo_relay_plugin::Result<()> {
    context.register_llm_stream_execution_intercept(
        name,
        priority,
        move |provider, request, _, next| {
            let next: LlmStreamExecutionNextFn = Arc::new(move |request| {
                let next = next.clone();
                Box::pin(async move {
                    let stream = next.open(request).await.map_err(FlowError::Internal)?;
                    Ok(LlmJsonStream::from_closeable(UpstreamStream(stream)))
                })
            });
            let run = intercept(&provider, request, LlmExecutionContext::default(), next);
            async move {
                let stream = run.await.map_err(sdk_error)?;
                let stream: LlmJsonAsyncStream =
                    Box::pin(stream.map(|item| item.map_err(sdk_error)));
                Ok(stream)
            }
        },
    )
}

/// Registers a tool execution intercept written against Relay's callback types.
fn register_tool(
    context: &mut PluginContext<'_>,
    name: &str,
    priority: i32,
    intercept: ToolExecutionFn,
) -> nemo_relay_plugin::Result<()> {
    context.register_tool_execution_intercept(name, priority, move |context, next| {
        let next: ToolExecutionNextFn = Arc::new(move |args| {
            let next = next.clone();
            Box::pin(async move { next.call(args).await.map_err(FlowError::Internal) })
        });
        let tool_context = ToolExecutionContext::new(context.tool_name, context.args)
            .with_tool_call_id(context.tool_call_id);
        let run = intercept(tool_context, next);
        async move { run.await.map_err(sdk_error) }
    })
}

/// Converts a cache error to the SDK's string error without double-wrapping.
///
/// Continuation errors arrive as SDK strings and are carried as
/// `FlowError::Internal`; returning the bare message keeps the caller's error
/// unchanged when the cache passes it through.
fn sdk_error(error: FlowError) -> String {
    match error {
        FlowError::Internal(message) => message,
        other => other.to_string(),
    }
}

nemo_relay_plugin::nemo_relay_plugin!(kind = "nvidia.response_cache", || ResponseCachePlugin);
