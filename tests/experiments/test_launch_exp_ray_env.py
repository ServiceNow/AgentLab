import os

import pytest

from agentlab.experiments import graph_execution_ray
from agentlab.experiments.launch_exp import run_experiments

ENV_VAR = "RAY_ENABLE_UV_RUN_RUNTIME_ENV"


class _NoOpAgentArgs:
    def prepare(self):
        pass

    def close(self):
        pass


class _NoOpExpArgs:
    def __init__(self):
        self.agent_args = _NoOpAgentArgs()

    def prepare(self, exp_root):
        pass


@pytest.fixture
def seen_flag(monkeypatch):
    """Replace the Ray calls in run_experiments and record the flag Ray would see."""
    seen = {}
    monkeypatch.setattr(
        graph_execution_ray.ray,
        "init",
        lambda *a, **kw: seen.setdefault("init", os.environ.get(ENV_VAR)),
    )
    monkeypatch.setattr(graph_execution_ray.ray, "shutdown", lambda *a, **kw: None)
    monkeypatch.setattr(graph_execution_ray, "execute_task_graph", lambda *a, **kw: None)
    return seen


def test_ray_backend_disables_uv_run_runtime_env(monkeypatch, tmp_path, seen_flag):
    monkeypatch.delenv(ENV_VAR, raising=False)
    run_experiments(1, [_NoOpExpArgs()], tmp_path, parallel_backend="ray")
    assert seen_flag["init"] == "0"


def test_ray_backend_keeps_user_value(monkeypatch, tmp_path, seen_flag):
    monkeypatch.setenv(ENV_VAR, "1")
    run_experiments(1, [_NoOpExpArgs()], tmp_path, parallel_backend="ray")
    assert seen_flag["init"] == "1"
