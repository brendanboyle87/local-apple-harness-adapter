"""Run supported harnesses in offline Harbor containers and collect OpenEnv traces."""

import asyncio
import json
import secrets
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict
from importlib.resources import files
from time import monotonic

import httpx
from harbor.agents.installed.opencode import OpenCode
from harbor.environments import factory
from harbor.environments.docker import COMPOSE_NO_NETWORK_PATH
from harbor.environments.docker.docker import DockerEnvironment
from harbor.models.environment_type import EnvironmentType
from harbor.models.task.config import NetworkMode
from openenv.core.harness.capture.server import create_app
from openenv.harbor.install_fixes import InterceptPi
from openenv.harbor.rollout import run_rollout
from safeagents.guard import Config

from .endpoint import ContextBudgetExhausted, chat_completion
from .safe_agents import SafetyAudit, TrainingScanner
from .telemetry import ATTEMPT, RELAY_ID, AttemptTelemetry
from .trace import InklingPiRollout, Rollout, Turn

PI_VERSION = "1.5.2"
OPENCODE_VERSION = "1.18.30"
RELAY_URL = "http://127.0.0.1:18765"
PI_RELAY_URL = RELAY_URL
DEFAULT_HARNESS = "pi"
HARNESSES = {
    "pi": "apple_harness_adapter.harbor:OfflinePi",
    "opencode": "apple_harness_adapter.harbor:OfflineOpenCode",
}
CAPTURE_CLIENT = ContextVar("capture_client")


class OfflineDocker(DockerEnvironment):
    """Enforce static Docker isolation even on Desktop kernels without Harbor's egress sidecar."""

    @classmethod
    def _egress_control_kernel_support(cls) -> bool:
        return False

    @property
    def capabilities(self):
        return super().capabilities.model_copy(update={"disable_internet": True, "stream": False})

    @property
    def _docker_compose_paths(self):
        return [*super()._docker_compose_paths, COMPOSE_NO_NETWORK_PATH]

    def validate_network_policy_support(self, network_policy=None) -> None:
        policy = network_policy or self.network_policy
        if policy.network_mode != NetworkMode.NO_NETWORK or self._is_windows_container:
            raise ValueError(
                "Offline Harbor trials require Linux containers and no-network in every phase"
            )

    async def _apply_network_policy(self, network_policy) -> None:
        self.validate_network_policy_support(network_policy)


@contextmanager
def offline_docker():
    # OpenEnv's runner selects a registered Harbor backend by name. The 0.25
    # Docker registry entry points that name at our static implementation for this run.
    entry = factory._ENVIRONMENT_REGISTRY[EnvironmentType.DOCKER]
    factory._ENVIRONMENT_REGISTRY[EnvironmentType.DOCKER] = entry._replace(
        module=__name__, class_name="OfflineDocker"
    )
    try:
        yield
    finally:
        factory._ENVIRONMENT_REGISTRY[EnvironmentType.DOCKER] = entry


class OfflineRelay:
    """Use the installed agent's OpenEnv seam over a container-local relay."""

    pinned_version: str

    async def install(self, environment) -> None:
        result = await self.exec_as_agent(environment, self.get_version_command())
        if result.return_code != 0 or (result.stdout or "").strip() != self.pinned_version:
            raise RuntimeError(
                f"The task image must preinstall {self.name()} {self.pinned_version}"
            )

    async def run(self, instruction, environment, context) -> None:
        if not isinstance(environment, DockerEnvironment):
            raise RuntimeError("The offline harness requires Harbor's Docker backend")
        container = await environment._run_docker_compose_command(["ps", "--quiet", "main"])
        container_id = container.stdout.strip()
        if not container_id or any(char not in "0123456789abcdef" for char in container_id):
            raise RuntimeError("Could not identify the Harbor container")
        inspect = await asyncio.create_subprocess_exec(
            "docker",
            "inspect",
            "--format",
            "{{.HostConfig.NetworkMode}}",
            container_id,
            stdout=asyncio.subprocess.PIPE,
        )
        network, _ = await inspect.communicate()
        if inspect.returncode or network.strip() != b"none":
            raise RuntimeError("The harness requires a Docker container with network mode `none`")

        relay = files("apple_harness_adapter").joinpath("relay.js").read_text(encoding="utf-8")
        process = await asyncio.create_subprocess_exec(
            "docker",
            "exec",
            "-i",
            "--user",
            "root",
            container_id,
            "node",
            "-e",
            relay,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            limit=8 * 2**20,
        )
        try:
            if await asyncio.wait_for(process.stdout.readline(), timeout=10) != b"ready\n":
                raise RuntimeError("The harness loopback relay did not start")
            bridge = asyncio.create_task(self._forward(process))
            agent = asyncio.create_task(super().run(instruction, environment, context))
            try:
                done, _ = await asyncio.wait((bridge, agent), return_when=asyncio.FIRST_COMPLETED)
                if bridge in done:
                    bridge.result()
                    raise RuntimeError("The harness loopback relay exited during the rollout")
                agent.result()
            finally:
                for task in (bridge, agent):
                    task.cancel()
                await asyncio.gather(bridge, agent, return_exceptions=True)
        finally:
            process.stdin.close()
            try:
                await asyncio.wait_for(process.wait(), timeout=5)
            except TimeoutError:
                process.kill()
                await process.wait()

    @staticmethod
    async def _forward(process) -> None:
        client = CAPTURE_CLIENT.get()
        telemetry = ATTEMPT.get()
        while line := await process.stdout.readline():
            request = json.loads(line)
            started = monotonic() if telemetry is not None else None
            token = RELAY_ID.set(request["id"]) if telemetry is not None else None
            response = None
            outcome = "error"
            try:
                response = await client.post(
                    "/v1/chat/completions",
                    content=request["body"],
                    headers={
                        "Authorization": request.get("authorization", ""),
                        "Content-Type": "application/json",
                    },
                )
                frame = {
                    "id": request["id"],
                    "status": response.status_code,
                    "contentType": response.headers.get("Content-Type", "application/json"),
                    "body": response.text,
                }
                process.stdin.write(json.dumps(frame).encode() + b"\n")
                await process.stdin.drain()
                outcome = "returned"
            except asyncio.CancelledError:
                outcome = "cancelled"
                raise
            finally:
                if telemetry is not None:
                    RELAY_ID.reset(token)
                    telemetry.record_relay(request["id"], monotonic() - started, response, outcome)


class OfflinePi(OfflineRelay, InterceptPi):
    pinned_version = PI_VERSION


class OfflineOpenCode(OfflineRelay, OpenCode):
    pinned_version = OPENCODE_VERSION

    async def exec_as_agent(self, environment, command, env=None, cwd=None, timeout_sec=None):
        offline_env = {
            "OPENCODE_DISABLE_AUTOUPDATE": "1",
            "OPENCODE_DISABLE_DEFAULT_PLUGINS": "1",
            "OPENCODE_DISABLE_LSP_DOWNLOAD": "1",
            "OPENCODE_DISABLE_MODELS_FETCH": "1",
            "OPENCODE_DISABLE_AUTOCOMPACT": "1",
        }
        return await super().exec_as_agent(
            environment, command, env=(env or {}) | offline_env, cwd=cwd, timeout_sec=timeout_sec
        )


def training_rollout(
    result, blocked_tool_calls: int = 0, *, rollout_type: type[Rollout] = Rollout
) -> Rollout:
    if not result.ok or result.reward is None or not result.trainable:
        raise RuntimeError(
            f"Harbor rollout {result.trial_name} failed: {result.error or result.findings}"
        )
    turns = []
    for row in result.turns:
        if row.discarded or not row.trainable or row.role != "agent":
            continue
        prompt = tuple(row.prompt_token_ids)
        completion = tuple(row.completion_token_ids)
        if row.loss_mask != [0] * len(prompt) + [1] * len(completion):
            raise RuntimeError(f"Unexpected partial completion mask in {result.trial_name}")
        turns.append(
            Turn(prompt, completion, tuple(row.per_token_logps), row.sampling_params["temperature"])
        )
    if (
        not turns
        or sum(len(turn.completion_token_ids) for turn in turns) != result.n_trainable_tokens
    ):
        raise RuntimeError(f"Incomplete trainable token accounting in {result.trial_name}")
    return rollout_type(
        result.task_name,
        tuple(turns),
        result.reward,
        sum(
            len(row.tool_calls) for row in result.turns if not row.discarded and row.role == "agent"
        ),
        blocked_tool_calls,
    )


async def collect_harbor(
    policy, args, trials_dir, save_attempt, task, *, previous_rollouts=(), save_collected=None
) -> list[Rollout]:
    harness_name = getattr(args, "harness", DEFAULT_HARNESS)
    harness = HARNESSES[harness_name]
    rollout_type = InklingPiRollout if getattr(policy, "backend", None) == "inkling-pi" else Rollout
    safety_attempt = ContextVar("safety_attempt")
    config = Config(scanner=TrainingScanner()) if args.safe_agents != "off" else None

    async def complete_request(request, audit, attempt_telemetry=None, measurement=None):
        if audit.error:
            return "safety_error", httpx.Response(
                500, json={"error": {"message": "SafeAgents review failed"}}
            )
        try:
            body = json.loads(request.content)
            if attempt_telemetry is not None:
                attempt_telemetry.begin_mlx_scope(measurement)
            try:
                payload = chat_completion(
                    policy,
                    body,
                    max_context=args.max_context,
                    max_output=args.max_output,
                    effort=args.effort,
                    include_undeclared=args.safe_agents == "enforce",
                    **({"telemetry": measurement} if measurement is not None else {}),
                )
            finally:
                if attempt_telemetry is not None:
                    attempt_telemetry.end_mlx_scope(measurement)
        except ContextBudgetExhausted as exc:
            return "context_rejected", httpx.Response(
                400, json={"error": {"code": "context_length_exceeded", "message": str(exc)}}
            )
        except (ValueError, KeyError, TypeError) as exc:
            outcome = "invalid_request"
            if measurement is not None and measurement.sampling_started:
                outcome = (
                    "sampling_error" if measurement.sampled_tokens is None else "invalid_completion"
                )
            return outcome, httpx.Response(400, json={"error": {"message": str(exc)}})
        if config is not None:
            started = monotonic() if measurement is not None else None
            try:
                await audit.review_response(body, payload, config)
            except Exception as exc:
                audit.error = f"{type(exc).__name__}: {exc}"
                return "safety_error", httpx.Response(
                    500, json={"error": {"message": "SafeAgents review failed"}}
                )
            finally:
                if measurement is not None:
                    measurement.safety_review_seconds = monotonic() - started
        return "returned", httpx.Response(200, json=payload)

    async def inference_request(request):
        if request.method != "POST" or request.url.path != "/v1/chat/completions":
            return httpx.Response(404)
        audit = safety_attempt.get()
        telemetry = ATTEMPT.get()
        if telemetry is None:
            _, response = await complete_request(request, audit)
            return response
        started = monotonic()
        measurement = telemetry.start_model_request(RELAY_ID.get())
        try:
            measurement.outcome, response = await complete_request(
                request, audit, telemetry, measurement
            )
            measurement.http_status = response.status_code
            return response
        except asyncio.CancelledError:
            measurement.outcome = "cancelled"
            raise
        finally:
            measurement.endpoint_seconds = monotonic() - started
            # Persist upstream counts before OpenEnv can substitute a synthetic budget reply.
            telemetry.record_endpoint(measurement)

    memory = None
    if getattr(args, "collect_only", False) or rollout_type is InklingPiRollout:
        import mlx.core as memory

    with offline_docker():
        engine = "http://mlx.local/v1"
        capture = create_app(
            llm_url=engine,
            model=policy.model_name,
            capture_level="tokens",
            max_output_tokens=args.max_output,
            admin_key=secrets.token_urlsafe(32),
        )
        # Keep MLX operations on its owning thread. OpenEnv still prepares,
        # normalizes and validates every inference request and response.
        capture.state.inference._client = httpx.AsyncClient(
            transport=httpx.MockTransport(inference_request),
            base_url=engine,
        )
        transport = httpx.ASGITransport(app=capture)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://capture.local"
        ) as client:
            reset = CAPTURE_CLIENT.set(client)
            try:
                rollouts = list(previous_rollouts)
                for attempt in range(len(rollouts), args.attempts):
                    audit = SafetyAudit(args.safe_agents)
                    attempt_token = safety_attempt.set(audit)
                    telemetry = (
                        AttemptTelemetry(
                            trials_dir.parent / f"attempt-{attempt + 1:02d}.requests.jsonl", memory
                        )
                        if memory is not None
                        else None
                    )
                    telemetry_token = ATTEMPT.set(telemetry)
                    try:
                        result = await run_rollout(
                            task_dir=task,
                            harness=harness,
                            sandbox="docker",
                            registry=capture.state.registry,
                            intercept_url=RELAY_URL,
                            model=policy.model_name,
                            trials_dir=trials_dir,
                            reward_key=args.reward_key,
                            purpose="train",
                            inference=capture.state.inference,
                            sampling={"temperature": args.temperature},
                            agent_step_limit=args.max_turns,
                        )
                    except BaseException as exc:
                        if telemetry is not None:
                            save_attempt(
                                attempt,
                                {
                                    "task_name": task.name,
                                    "ok": False,
                                    "exception_type": type(exc).__name__,
                                    "reward": None,
                                    "effective_reward": None,
                                    "turns": [],
                                    "safe_agents": asdict(audit),
                                    "efficiency": telemetry.finish(None, None, harness_name),
                                },
                            )
                        raise
                    finally:
                        ATTEMPT.reset(telemetry_token)
                        safety_attempt.reset(attempt_token)
                    record = result.model_dump(mode="json") | {
                        "safe_agents": asdict(audit),
                        "effective_reward": None,
                    }
                    if telemetry is not None:
                        record["efficiency"] = telemetry.finish(
                            result, trials_dir / result.trial_name, harness_name
                        )
                    try:
                        if audit.error:
                            record["ok"] = False
                            raise RuntimeError(
                                f"SafeAgents failed in {result.trial_name}: {audit.error}"
                            )
                        rollout = training_rollout(
                            result, audit.blocked_tool_calls, rollout_type=rollout_type
                        )
                        record["effective_reward"] = rollout.reward
                        rollouts.append(rollout)
                    finally:
                        save_attempt(attempt, record)
                    if save_collected is not None:
                        save_collected(rollouts)
                return rollouts
            finally:
                CAPTURE_CLIENT.reset(reset)
                await capture.state.inference.aclose()
