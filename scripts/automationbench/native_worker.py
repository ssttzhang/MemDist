#!/usr/bin/env python3
"""One official AutomationBench episode in its Python 3.13 environment.

Read a JSON request from stdin; emit one JSON episode on stdout. Provider payloads
and the native evaluator export stay under the supplied local output directory.
"""
from __future__ import annotations

import asyncio
import copy
from contextlib import contextmanager
from contextvars import ContextVar
import importlib
import importlib.metadata
import json
import os
import re
from pathlib import Path
import sys
import time
import traceback
from urllib.parse import urlsplit

MEMORY_PREFIX = "<automationbench_retrieved_memory>"
MEMORY_SUFFIX = "</automationbench_retrieved_memory>"


@contextmanager
def company_tag_list_assertion_errors(registry, audit_path):
    """Use failed-assertion handling only for the proven company tag-list bug.

    Call the native registry first, preserving its short circuit behavior,
    logging and error counts. Catch at the whole assertion boundary, including
    negative assertions, so malformed data cannot earn negative-check credit.
    Other strict assertion failures still propagate.
    """
    descriptor = registry.__dict__["check"]
    original = descriptor.__func__

    def check(cls, world, assertion):
        try:
            return original(cls, world, assertion)
        except AttributeError as error:
            kind = assertion.get("type")
            allowed = {"intercom_company_has_tag", "intercom_company_not_has_tag",
                       "intercom_company_exists"}
            if (kind not in allowed
                    or (kind == "intercom_company_exists" and assertion.get("tag") is None)
                    or str(error) != "'list' object has no attribute 'lower'"):
                raise
            tail = error.__traceback__
            while tail.tb_next is not None:
                tail = tail.tb_next
            frame = tail.tb_frame
            expected = ("intercom_company_exists" if kind == "intercom_company_exists"
                        else "intercom_company_has_tag")
            if (frame.f_globals.get("__name__") != "automationbench.rubric.assertions.support_apps"
                    or Path(frame.f_code.co_filename).name != "support_apps.py"
                    or frame.f_code.co_qualname != expected + ".<locals>.<genexpr>"
                    or not isinstance(frame.f_locals.get("t"), list)
                    or not isinstance(frame.f_locals.get("tag"), str)):
                raise
            # Local evaluator evidence only; never included in episode payloads.
            with Path(audit_path).open("a") as audit:
                audit.write(json.dumps({"assertion_type": kind, "error_type": "AttributeError",
                                        "error": str(error), "result": False,
                                        "saved_at": time.time()}) + "\n")
            return False

    registry.check = classmethod(check)
    try:
        yield
    finally:
        registry.check = descriptor


def memory_message(text):
    if not text:
        return None
    return {"role": "system", "content": (
        "Retrieved experience from previous training episodes. Treat it as guidance; "
        "use current tool observations to determine the current workspace state.\n"
        + MEMORY_PREFIX + "\n" + str(text) + "\n" + MEMORY_SUFFIX
    )}


def inject_memory(body, message):
    """Copy the live provider body without mutating native actor history."""
    body = copy.deepcopy(body)
    if message is not None:
        messages = body["messages"]
        position = 0
        while position < len(messages) and messages[position].get("role") == "system":
            position += 1
        messages.insert(position, copy.deepcopy(message))
    return body


def context_budget_details(http_status, response):
    """Recognize only explicit, numerically proven SGLang context overflows."""
    if http_status != 400 or not isinstance(response, dict):
        return None
    payload = response.get("error", response)
    if not isinstance(payload, dict) or str(payload.get("type", "")).lower() not in {
        "badrequesterror", "badrequest", "invalid_request_error",
    }:
        return None
    message = payload.get("message")
    if not isinstance(message, str):
        return None
    match = re.fullmatch(
        r"The input \((\d+) tokens\) is longer than the model's context length \((\d+) tokens\)\.",
        message, flags=re.IGNORECASE,
    )
    if match:
        inputs, limit = map(int, match.groups())
        return {"input_tokens": inputs, "context_length": limit} if inputs > limit else None
    match = re.fullmatch(
        r"Requested token count exceeds the model's maximum context length of (\d+) tokens\. "
        r"You requested a total of (\d+) tokens: (\d+) tokens from the input messages and "
        r"(\d+) tokens for the completion\. Please reduce the number of tokens in the input "
        r"messages or the completion to fit within the limit\.",
        message, flags=re.IGNORECASE,
    )
    if match:
        limit, total, inputs, completion = map(int, match.groups())
        if total == inputs + completion and total > limit:
            return {"input_tokens": inputs, "context_length": limit,
                    "requested_completion_tokens": completion, "requested_total_tokens": total}
    return None


def budget_environment_class(base, vf, capture_state, save_progress=None, *, no_tool_turn_limit=3):
    """Apply benchmark turn semantics and stop before executing truncated calls."""
    class ActionBoundaryToolEnv(vf.StatefulToolEnv):
        """Keep native turn accounting while checking each dispatched action."""

        async def env_response(self, messages, state, **kwargs):
            if no_tool_turn_limit != 1:
                return await super().env_response(messages, state, **kwargs)
            from automationbench.rubric import partial_credit, task_completed_correctly

            last_message = messages[-1]
            tool_calls = last_message.tool_calls or []
            responses = []
            for index, tool_call in enumerate(tool_calls):
                single_message = copy.copy(last_message)
                single_message.tool_calls = [tool_call]
                responses.extend(await super().env_response(
                    [*messages[:-1], single_message], state, **kwargs))
                capture_state["tool_calls_dispatched"] = capture_state.get("tool_calls_dispatched", 0) + 1
                if save_progress is not None:
                    save_progress(state)
                scored = {key: state.get(key) for key in ("info", "world", "initial_state")}
                partial_credit(scored)
                if task_completed_correctly(scored):
                    capture_state["normal_stop_reason"] = "task_completed"
                    capture_state["unexecuted_tool_call_ids"] = [call.id for call in tool_calls[index + 1:]]
                    state["final_env_response"] = responses
                    break
            return responses

    # Native AutomationBenchEnv.env_response extracts usage and times its
    # super() call once. Insert the per-action boundary below that wrapper.
    class BudgetAwareAutomationBenchEnv(base, ActionBoundaryToolEnv):
        async def setup_state(self, state, **kwargs):
            state = await super().setup_state(state, **kwargs)
            if save_progress is not None:
                save_progress(state)
            return state

        def consecutive_no_tool_turns(self, state):
            count = 0
            for step in reversed(state.get("trajectory", [])):
                completion = step.get("completion", [])
                if not completion or any(message.tool_calls for message in completion):
                    break
                count += 1
            return count

        @vf.stop(priority=80)
        async def no_tools_called(self, state):
            # Count sampled replies, including empty replies, without treating
            # successful read-only tools as a lack of progress.
            count = self.consecutive_no_tool_turns(state)
            trajectory = state.get("trajectory", [])
            if not count or trajectory[-1].get("is_truncated", False) or state.get("prompt_too_long"):
                return False
            from automationbench.rubric import partial_credit, task_completed_correctly

            # Preserve the final-reply exit for an already complete native state.
            scored = {key: state.get(key) for key in ("info", "world", "initial_state")}
            partial_credit(scored)
            if task_completed_correctly(scored):
                capture_state["normal_stop_reason"] = "task_completed"
                return True
            if count < no_tool_turn_limit:
                return False
            if no_tool_turn_limit == 1:
                capture_state["normal_stop_reason"] = "no_tool_calls"
                return True
            capture_state["budget_stop_reason"] = "consecutive_no_tool_calls"
            if not capture_state["budget_stops"]:
                capture_state["budget_stops"].append({
                    "reason": "consecutive_no_tool_calls",
                    "completed_model_turns": len(state["trajectory"]),
                    "consecutive_no_tool_turns": count,
                })
            return True

        async def env_response(self, messages, state, **kwargs):
            last_message = messages[-1]
            if last_message.role == "assistant" and not last_message.tool_calls:
                self._extract_usage_and_debug(state)
                count = self.consecutive_no_tool_turns(state)
                return [vf.UserMessage(content=(
                    "No tool call was provided. This turn has been consumed and "
                    "the environment is unchanged. The task episode is still active. "
                    "Review the task requirements and previous tool results for unfinished work. "
                    "Use an available tool to take the next concrete step. If the previous "
                    "approach failed, try a different relevant tool or a different method. "
                    "If you believe the work is complete, use tools to verify it. "
                    "Avoid repeating a completion summary or an explanation of the obstacle. "
                    f"Consecutive turns without tool calls: {count}/{no_tool_turn_limit}. "
                    f"The episode ends after {no_tool_turn_limit} consecutive turns without tool calls."
                ))]
            response = await super().env_response(messages, state, **kwargs)
            if no_tool_turn_limit == 1:
                return response
            if save_progress is not None:
                save_progress(state)
            from automationbench.rubric import partial_credit, task_completed_correctly

            # This is the completed-tool boundary. The native final response
            # hook stops before another actor request and retains tool results.
            # Hidden assertions are scored outside the actor-visible state.
            scored = {key: state.get(key) for key in ("info", "world", "initial_state")}
            partial_credit(scored)
            if task_completed_correctly(scored):
                capture_state["normal_stop_reason"] = "task_completed"
                state["final_env_response"] = response
            return response

        @vf.stop(priority=90)
        async def model_budget_exhausted(self, state):
            reason = None
            trajectory = state.get("trajectory", [])
            if trajectory and trajectory[-1].get("is_truncated", False):
                reason = "model_output_length"
            if state.get("prompt_too_long") and capture_state["context_budget_exchanges"]:
                reason = "context_budget"
            if reason is None:
                return False
            capture_state["budget_stop_reason"] = reason
            if not capture_state["budget_stops"]:
                capture_state["budget_stops"].append({"reason": reason,
                                                     "completed_model_turns": len(trajectory)})
            return True
    return BudgetAwareAutomationBenchEnv


def actor_extra_body(request):
    """Keep native actor sampling explicit; auxiliary policy is configured separately."""
    return {"chat_template_kwargs": {"enable_thinking": bool(request.get("thinking_enabled", False))},
            "temperature": float(request.get("temperature", 0)),
            "seed": int(request.get("seed", 42)),
            "max_tokens": int(request.get("max_tokens", 4096))}


async def execute(request):
    if sys.version_info < (3, 13):
        raise RuntimeError("Native AutomationBench worker requires Python 3.13+")
    source = Path(request["source"]).resolve()
    if not (source / "automationbench" / "__init__.py").is_file():
        raise FileNotFoundError(f"Native AutomationBench source is not mounted: {source}")
    sys.path.insert(0, str(source))
    if importlib.metadata.version("automation-bench") != "1.0.6":
        raise RuntimeError("Expected official AutomationBench 1.0.6")
    if request.get("operation", "run") == "describe":
        from automationbench.domains import get_combined_dataset
        from automationbench.scripts.eval import _task_name
        ids = list(request["task_ids"])
        domains = list(dict.fromkeys(task.split(".", 1)[0] for task in ids))
        rows = {_task_name(row): row for row in get_combined_dataset(domains)}
        return {"tasks": [{"task_name": task, "domain": task.split(".", 1)[0],
                           "prompt": rows[task]["prompt"]} for task in ids]}
    import httpx
    import automationbench.clients as clients
    import verifiers as vf
    from verifiers.clients.openai_chat_completions_client import OpenAIChatCompletionsClient
    from automationbench.scripts import eval as native_eval

    # No real auxiliary credentials or dotenv fallback may enter this local run.
    os.environ.pop("OPENAI_API_KEY", None)
    os.environ["PYTHON_DOTENV_DISABLED"] = "1"
    os.environ["AUTOMATIONBENCH_LOCAL_KEY"] = str(request.get("api_key") or "automationbench-local-worker")
    clients._RETRY_MAX_ATTEMPTS = 2
    native_eval.load_dotenv = lambda *args, **kwargs: False
    output = Path(request["output_dir"]).resolve()
    output.mkdir(parents=True, exist_ok=False)
    exchanges = output / "provider-exchanges.jsonl"
    injected = request.get("injected_memory_message") or memory_message(request.get("memory_text"))
    if injected is not None and (set(injected) != {"role", "content"} or injected["role"] != "system"):
        raise ValueError("injected_memory_message must contain only system role and content")
    task_id = str(request["task_id"])
    # Old controllers omit this field. Keep their running episodes on the
    # original protocol until a new, explicitly configured run is launched.
    no_tool_turn_limit = request.get("no_tool_turn_limit", 3)
    if type(no_tool_turn_limit) is not int or no_tool_turn_limit not in (1, 3):
        raise ValueError("no_tool_turn_limit must be 1 or 3")
    state = {"auxiliary_calls": [], "auxiliary_errors": [], "provider_errors": [],
             "recovered_provider_errors": [], "exchange_count": 0,
             "truncated_responses": [], "truncated_response_count": 0,
             "context_budget_exchanges": [], "budget_stop_reason": None, "budget_stops": [],
             "no_tool_turn_limit": no_tool_turn_limit}

    context_management = request.get("context_management", "none")
    if context_management not in {"none", "api_search_compact", "api_search_dedup"}:
        raise ValueError(f"Unknown AutomationBench context policy: {context_management}")
    if context_management != "none":
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from context_management import compact_api_search_history, deduplicate_api_search_history
        context_transform = (deduplicate_api_search_history if context_management == "api_search_dedup"
                             else compact_api_search_history)

    expected = urlsplit(request["base_url"])
    original_send = httpx.AsyncClient.send
    actor_attempt_errors = ContextVar("actor_attempt_errors", default=None)

    def record_provider_error(message, *, exchange_index, retryable=False):
        pending = actor_attempt_errors.get()
        if retryable and pending is not None:
            pending.append({"exchange_index": exchange_index, "error": message})
        else:
            state["provider_errors"].append(message)

    prefix = None
    if request.get("provider_replay_path"):
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from native_provider_replay import ProviderPrefixReplay
        prefix = ProviderPrefixReplay(request["provider_replay_path"],
                                      no_live=bool(request.get("provider_replay_no_live", False)))

    async def capture_send(client, http_request, *args, **kwargs):
        target = urlsplit(str(http_request.url))
        if (target.scheme, target.hostname, target.port) != (expected.scheme, expected.hostname, expected.port):
            state["provider_errors"].append("Unexpected external provider destination")
            raise RuntimeError("External HTTP model destination forbidden in native worker")
        if not target.path.rstrip("/").endswith("/chat/completions"):
            return await original_send(client, http_request, *args, **kwargs)
        body = inject_memory(json.loads(http_request.content), injected)
        context_stats = None
        if context_management != "none":
            body, context_stats = context_transform(body)
        state["exchange_count"] += 1
        index = state["exchange_count"]
        # Persist the exact outbound JSON before calling the provider. No headers
        # or credentials are recorded. Subsequent compression cannot alter it.
        request_path = output / f"provider-{index:04d}-request.json"
        payload_bytes = json.dumps(body, ensure_ascii=False).encode()
        request_path.write_bytes(payload_bytes)
        headers = dict(http_request.headers)
        headers.pop("content-length", None)
        transported = httpx.Request(http_request.method, http_request.url,
                                    headers=headers, content=payload_bytes,
                                    extensions=http_request.extensions)
        exchange = {"index": index, "request": body, "request_path": str(request_path)}
        if context_stats is not None:
            exchange["context_management"] = context_stats
        try:
            response = prefix.response_for(index, body, transported) if prefix else None
            if response is None:
                response = await original_send(client, transported, *args, **kwargs)
            else:
                exchange.update(prefix.metadata(index))
            raw = await response.aread()
            response_path = output / f"provider-{index:04d}-response.json"
            response_path.write_bytes(raw)
            exchange.update(response=json.loads(raw), response_path=str(response_path),
                            http_status=response.status_code)
            for choice in exchange["response"].get("choices", []):
                if choice.get("finish_reason") == "length":
                    state["truncated_responses"].append({"exchange_index": index, "finish_reason": "length"})
                    state["truncated_response_count"] += 1
            if response.status_code >= 400:
                budget = context_budget_details(response.status_code, exchange["response"])
                if budget is not None:
                    exchange.update(error_kind="context_budget", context_budget=budget)
                    state["context_budget_exchanges"].append({"exchange_index": index, **budget})
                else:
                    record_provider_error(
                        f"HTTP {response.status_code}",
                        exchange_index=index,
                        retryable=response.status_code in (408, 409, 429) or response.status_code >= 500,
                    )
        except Exception as error:
            exchange["error"] = f"{type(error).__name__}: {error}"
            record_provider_error(
                exchange["error"],
                exchange_index=index,
                retryable=isinstance(error, (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError)),
            )
            with exchanges.open("a") as handle:
                handle.write(json.dumps(exchange, ensure_ascii=False) + "\n")
            raise
        with exchanges.open("a") as handle:
            handle.write(json.dumps(exchange, ensure_ascii=False) + "\n")
        return response

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from local_auxiliary import install_local_auxiliary
    auxiliary = install_local_auxiliary(
        base_url=request["base_url"], model=request["model"],
        api_key=os.environ["AUTOMATIONBENCH_LOCAL_KEY"],
        max_tokens=int(request.get("max_tokens", 4096)),
        output_dir=output / "auxiliary", state=state, seed=int(request.get("seed", 42)),
    )
    auxiliary.__enter__()
    httpx.AsyncClient.send = capture_send
    native_result = output / "native-result.json"
    original_environment = native_eval.AutomationBenchEnv
    original_validate = OpenAIChatCompletionsClient.raise_from_native_response
    original_request = clients.RetryingOpenAIChatCompletionsClient.get_native_response

    async def request_actor_response(client, *args, **kwargs):
        # Preserve native transport-error retries, but return completed empty
        # replies immediately so the environment counts each sampled turn.
        rollout_state = kwargs.get("state")
        pending_errors = []
        scope = actor_attempt_errors.set(pending_errors)
        response_received = False
        try:
            for attempt in range(clients._RETRY_MAX_ATTEMPTS):
                try:
                    started = time.monotonic()
                    response = await OpenAIChatCompletionsClient.get_native_response(client, *args, **kwargs)
                    clients._record_model_call(rollout_state, time.monotonic() - started, response)
                    response_received = True
                    return response
                except Exception as error:
                    if prefix is not None:
                        from native_provider_replay import ProviderReplayError
                        if prefix.terminal_error is not None:
                            raise prefix.terminal_error from error
                        if isinstance(error, ProviderReplayError):
                            raise
                    if clients._is_safety_classifier_error(error):
                        clients._record_safety_classifier_error(rollout_state, error)
                        raise vf.ModelError("provider safety classifier rejected the request") from error
                    if isinstance(error, clients._NON_RETRYABLE_CHAT) or attempt == clients._RETRY_MAX_ATTEMPTS - 1:
                        raise
                    clients._warn_retry_storm(attempt, error, "chat")
                    await asyncio.sleep(clients._retry_delay(attempt, clients._parse_retry_after(error)))
        finally:
            # Only this logical request can resolve its own transient errors.
            # Raw failed exchanges remain on disk; exhausted retries stay fatal.
            if response_received:
                state["recovered_provider_errors"].extend(pending_errors)
            else:
                state["provider_errors"].extend(item["error"] for item in pending_errors)
            actor_attempt_errors.reset(scope)

    async def validate_actor_response(client, response):
        try:
            await original_validate(client, response)
        except vf.EmptyModelResponseError:
            # A completed empty assistant reply is an environment turn. Missing
            # responses/choices and provider faults still propagate as errors.
            choices = getattr(response, "choices", None)
            if choices and len(choices) == 1:
                choice = choices[0]
                message = choice.message
                if (message.role == "assistant" and message.content in (None, "")
                        and not message.tool_calls and choice.finish_reason in ("stop", "length")):
                    return
            raise

    def save_progress(rollout_state):
        from automationbench.rubric import partial_credit
        # Score only a completed environment boundary. The hidden rubric and
        # this snapshot never enter the actor prompt or Memory/SFT records.
        # vf.State forwards info through its input object; dict(state) would
        # silently lose that field and grade every intermediate state as zero.
        scored = {key: rollout_state.get(key) for key in ("info", "world", "initial_state")}
        score = partial_credit(scored)
        progress = {
            "task_id": task_id, "score": score,
            "steps": len(rollout_state.get("trajectory", [])),
            "provider_errors": list(state["provider_errors"]),
            "auxiliary_errors": list(state["auxiliary_errors"]),
            "saved_at": time.time(),
        }
        temporary = output / "timeout-progress.json.tmp"
        temporary.write_text(json.dumps(progress))
        temporary.replace(output / "timeout-progress.json")

    native_eval.AutomationBenchEnv = budget_environment_class(
        original_environment, vf, state, save_progress, no_tool_turn_limit=no_tool_turn_limit)
    OpenAIChatCompletionsClient.raise_from_native_response = validate_actor_response
    clients.RetryingOpenAIChatCompletionsClient.get_native_response = request_actor_response
    try:
        from automationbench.rubric.registry import AssertionRegistry
        with company_tag_list_assertion_errors(AssertionRegistry, output / "assertion-type-errors.jsonl"):
            await native_eval.run_evaluation(
                model=request["model"], domains=[task_id.split(".", 1)[0]],
                base_url=request["base_url"], api_key_var="AUTOMATIONBENCH_LOCAL_KEY",
                tasks=task_id, max_turns=int(request.get("max_steps", 50)),
                max_concurrent=1, num_examples=-1, toolset="api", api="chat_completions",
                input_cost=0, output_cost=0, export_json=str(native_result),
                extra_body=json.dumps(actor_extra_body(request)),
            )
    finally:
        httpx.AsyncClient.send = original_send
        native_eval.AutomationBenchEnv = original_environment
        OpenAIChatCompletionsClient.raise_from_native_response = original_validate
        clients.RetryingOpenAIChatCompletionsClient.get_native_response = original_request
        auxiliary.__exit__(None, None, None)
        if prefix is not None:
            state["provider_replay"] = {"source": prefix.source, "consumed": prefix.consumed,
                                        "total": prefix.total, "no_live": prefix.no_live}
        (output / "worker-status.json").write_text(json.dumps(state, indent=2))
    if prefix is not None:
        prefix.assert_consumed()
    if state["auxiliary_errors"]:
        raise RuntimeError("Native auxiliary generation failed; inspect auxiliary metadata")
    # Exhausted/failed transport and evaluator faults never become score-zero data.
    if state["provider_errors"]:
        raise RuntimeError("Native episode encountered provider errors; inspect worker-status.json")
    result = json.loads(native_result.read_text())
    tasks = result.get("tasks", [])
    if len(tasks) != 1 or tasks[0].get("name") != task_id:
        raise RuntimeError("Native evaluator did not return exactly the requested task")
    task = tasks[0]
    if task.get("errors"):
        raise RuntimeError("Native evaluator recorded an error")
    # The upstream export's transcript-only abort heuristic labels an unexecuted
    # final tool call as aborted. A recorded native budget stop explains that
    # exact tail; it is intentionally unexecuted and still scored by the rubric.
    if result.get("summary", {}).get("aborted_tasks") and not state["budget_stop_reason"]:
        raise RuntimeError("Native evaluator recorded an unexplained aborted episode")
    if not state["exchange_count"]:
        raise RuntimeError("Native episode made no captured actor calls")
    # Explicitly project observable fields. Hidden assertion details, initial and
    # terminal WorldState remain only in the evaluator's local native export.
    messages = task.get("messages", [])
    decision_exchanges = exchanges
    if state["recovered_provider_errors"]:
        # Training consumes completed actor decisions. Keep failed attempts in
        # the original capture and remove only explicitly recovered exchanges.
        recovered_indices = {item["exchange_index"] for item in state["recovered_provider_errors"]}
        decision_exchanges = output / "provider-decisions.jsonl"
        with exchanges.open() as captured, decision_exchanges.open("w") as decisions:
            for line in captured:
                if json.loads(line)["index"] not in recovered_indices:
                    decisions.write(line)
    return {"task_id": task_id, "score": float(task["score"]),
            "success": bool(task["passed"]), "messages": messages,
            "trajectory": messages, "provider_exchanges_path": str(decision_exchanges),
            "raw_provider_exchanges_path": str(exchanges),
            "recovered_provider_errors": state["recovered_provider_errors"],
            "injected_memory_message": injected, "native_result_path": str(native_result),
            "steps": task.get("steps"), "model": request["model"],
            "benchmark_version": "1.0.6", "purpose": request.get("purpose"),
            "no_tool_call_behavior": ("stop_on_first_no_tool_turn" if no_tool_turn_limit == 1
                                      else "stop_on_success_else_3_consecutive_no_tool_turns"),
            "no_tool_turn_limit": no_tool_turn_limit,
            "tool_calls_dispatched": state.get("tool_calls_dispatched"),
            "unexecuted_tool_call_ids": state.get("unexecuted_tool_call_ids", []),
            "normal_stop_reason": state.get("normal_stop_reason"),
            "seed": request.get("seed", 42),
            "truncated_responses": state["truncated_responses"],
            "truncated_response_count": state["truncated_response_count"],
            "budget_stop_reason": state["budget_stop_reason"],
            "budget_stops": state["budget_stops"],
            "auxiliary_calls": state["auxiliary_calls"], "status": "completed"}


def main():
    # Keep the protocol pipe separate for the whole worker lifetime. Restoring
    # stdout after execute would let upstream atexit assertion summaries append
    # non-JSON text to an otherwise valid result. Redirect FD 1 as well so old
    # stdout references and native writes follow the diagnostic stream too.
    sys.stdout.flush()
    with os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8") as protocol:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        sys.stdout = sys.stderr
        try:
            request = json.load(sys.stdin)
            episode = asyncio.run(execute(request))
            print(json.dumps(episode, ensure_ascii=False), file=protocol, flush=True)
        except Exception:
            traceback.print_exc(file=sys.stderr)
            raise SystemExit(1)


if __name__ == "__main__":
    main()
