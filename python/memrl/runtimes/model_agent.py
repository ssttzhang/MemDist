"""One-turn ``ModelRuntime`` adapter for no-tool AgentRuntime calls."""

from __future__ import annotations

from collections.abc import Iterator

from memrl.contracts.model_runtime import (
    ModelMessage,
    ModelRuntime,
    ModelTurnRequest,
    ModelTurnTimeoutError,
)
from memrl.contracts.runtime import (
    AgentMessage,
    AgentResult,
    AgentRunRequest,
    RuntimeEvent,
    RuntimeEventKind,
    ToolGateway,
)
from memrl.domain.plugin import PluginManifest, PluginSource
from memrl.runtimes.openai_sse_model import OpenAiSseModelRuntimeError


class SingleTurnModelAgentRuntime:
    """Expose one no-tool model completion through the AgentRuntime contract.

    The configurable plugin identity lets a benchmark use the same declared
    experiment Runtime for its primary scripted driver and post-case reflection.
    """

    component_id = "single_turn_model_agent_runtime_v1"

    def __init__(
        self,
        model_runtime: ModelRuntime,
        *,
        plugin_id: str | None = None,
        plugin_version: str = "0.1.0",
    ) -> None:
        self._model_runtime = model_runtime
        self._plugin_id = plugin_id or self.component_id
        self._plugin_version = plugin_version

    @property
    def manifest(self) -> PluginManifest:
        return PluginManifest(
            plugin_id=self._plugin_id,
            version=self._plugin_version,
            interface_version="1",
            source=PluginSource(distribution="memrl-framework", source_hash="in-tree"),
            config_schema="single_turn_model_agent_runtime/v1",
            capabilities=["single_turn", "no_tools", "raw_transport_logging", "usage"],
            deterministic=self._model_runtime.manifest.deterministic,
            replayable=self._model_runtime.manifest.replayable,
        )

    @staticmethod
    def _model_message(message: AgentMessage) -> ModelMessage:
        return ModelMessage(
            role=message.role,
            content=message.content,
            tool_call_id=message.tool_call_id,
        )

    def run(self, request: AgentRunRequest, tool_gateway: ToolGateway) -> Iterator[RuntimeEvent]:
        del tool_gateway
        if request.tools:
            raise ValueError("SingleTurnModelAgentRuntime does not accept tools")
        messages = [self._model_message(message) for message in request.messages]
        if request.memory_context is not None and request.memory_context.injected_text:
            messages.insert(
                0,
                ModelMessage(
                    role="system",
                    content="Prior experience:\n" + request.memory_context.injected_text,
                ),
            )
        try:
            execution = self._model_runtime.complete(
                ModelTurnRequest(
                    request_id=f"{request.episode_id}:model:turn:1",
                    episode_id=request.episode_id,
                    messages=messages,
                    tools=[],
                    seed=request.seed % 2_147_483_647,
                    max_output_tokens=request.budget.max_output_tokens,
                    timeout_seconds=request.budget.max_wall_time_seconds,
                    tool_choice="none",
                )
            )
        except OpenAiSseModelRuntimeError as exc:
            raws = [*exc.prior_raw_requests]
            if exc.raw_request is not None:
                raws.append(exc.raw_request)
            for raw in raws:
                yield RuntimeEvent(
                    kind=RuntimeEventKind.PROVIDER_RAW_REQUEST, payload=raw.model_dump(mode="json")
                )
            if exc.raw_response is not None:
                yield RuntimeEvent(
                    kind=RuntimeEventKind.PROVIDER_RAW_RESPONSE,
                    payload=exc.raw_response.model_dump(mode="json"),
                )
            raise
        except ModelTurnTimeoutError as exc:
            for raw in [*exc.record.prior_raw_requests, exc.record.raw_request]:
                yield RuntimeEvent(
                    kind=RuntimeEventKind.PROVIDER_RAW_REQUEST, payload=raw.model_dump(mode="json")
                )
            yield RuntimeEvent(
                kind=RuntimeEventKind.PROVIDER_TIMEOUT,
                payload=exc.record.timeout.model_dump(mode="json"),
            )
            raise
        for raw_request in [*execution.prior_raw_requests, execution.raw_request]:
            yield RuntimeEvent(
                kind=RuntimeEventKind.PROVIDER_RAW_REQUEST,
                payload=raw_request.model_dump(mode="json"),
            )
        yield RuntimeEvent(kind=RuntimeEventKind.TURN_START, payload={"turn_index": 1})
        for response in execution.raw_responses:
            yield RuntimeEvent(
                kind=RuntimeEventKind.PROVIDER_RAW_RESPONSE,
                payload=response.model_dump(mode="json"),
            )
        message = execution.result.message
        if message.tool_calls:
            raise ValueError("SingleTurnModelAgentRuntime model attempted a tool call")
        yield RuntimeEvent(
            kind=RuntimeEventKind.MESSAGE,
            payload={
                "message": AgentMessage(role="assistant", content=message.content).model_dump(
                    mode="json"
                )
            },
        )
        yield RuntimeEvent(
            kind=RuntimeEventKind.USAGE,
            payload=execution.result.usage.model_dump(mode="json"),
        )
        yield RuntimeEvent(
            kind=RuntimeEventKind.FINISHED,
            payload={
                "result": AgentResult(
                    episode_id=request.episode_id,
                    final_text=message.content,
                    num_turns=1,
                    finish_reason=execution.result.finish_reason,
                ).model_dump(mode="json")
            },
        )
