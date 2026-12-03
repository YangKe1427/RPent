# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Exercise native RoboLab ownership without launching Isaac Sim."""

import asyncio
import sys
from pathlib import Path
from threading import Event
from types import ModuleType, SimpleNamespace

import httpx

from robots.rl.pool.http_app import create_app
from robots.rl.pool.worker import _build_worker_parser, _run_worker
from robots.rl.server import SimPoolManager, _WorkerSessionHost
from robots.robolab import episode_server
from tests.unit_tests.robots.robolab.test_episode_primitives import NativeScene


def test_worker_reuses_runtime_and_closes_each_scene(monkeypatch, tmp_path):
    events = []

    class Runtime:
        def __init__(self, *, cuda_device, scratch_dir):
            events.append(("application", cuda_device))

        def open_episode(self, *, task, seed, max_episode_steps, save_dir):
            events.append(("open", task, seed, max_episode_steps, save_dir))
            self.active = True
            return object()

        def close_episode(self):
            if getattr(self, "active", False):
                self.active = False
                events.append(("scene",))

        def close(self):
            events.append(("shutdown",))

    monkeypatch.setattr(episode_server, "RoboLabEpisodeRuntime", Runtime, raising=False)
    host = _WorkerSessionHost("robolab", None, 120.0, None, None, 4)
    host.start()
    host._build_env({"task_name": "BananaInBowlTask", "seed": 0}, 120)
    host.close()
    host._build_env(
        {"task_name": "FruitsOrangesOnPlateTask", "seed": 1},
        180,
        record_artifacts=True,
        output_dir=str(tmp_path),
    )
    host.close()
    host.shutdown()
    assert events == [
        ("application", 4),
        ("open", "BananaInBowlTask", 0, 120, None),
        ("scene",),
        ("open", "FruitsOrangesOnPlateTask", 1, 180, Path(tmp_path) / "native"),
        ("scene",),
        ("shutdown",),
    ]


def test_contact_object_guard_strips_missing_scene_attributes(monkeypatch):
    seen = []

    def fake_create_contact_sensors(env_cfg):
        seen.append(list(env_cfg.contact_object_list))
        for name in env_cfg.contact_object_list:
            assert hasattr(env_cfg.scene, name)

    fake_csu = ModuleType("robolab.core.sensors.contact_sensor_utils")
    fake_csu.create_contact_sensors = fake_create_contact_sensors
    fake_cfg = ModuleType("robolab.core.environments.config")
    fake_cfg.create_contact_sensors = fake_create_contact_sensors

    for mod_name, mod_obj in (
        ("robolab", ModuleType("robolab")),
        ("robolab.core", ModuleType("robolab.core")),
        ("robolab.core.sensors", ModuleType("robolab.core.sensors")),
        ("robolab.core.sensors.contact_sensor_utils", fake_csu),
        ("robolab.core.environments", ModuleType("robolab.core.environments")),
        ("robolab.core.environments.config", fake_cfg),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod_obj)
    sys.modules["robolab.core.sensors"].contact_sensor_utils = fake_csu
    sys.modules["robolab.core.environments"].config = fake_cfg

    episode_server._install_contact_object_guard()
    episode_server._install_contact_object_guard()  # idempotent

    env_cfg = SimpleNamespace(
        _task_name="WhiteMugInCenterOfTableTask",
        scene=SimpleNamespace(mug=object(), table=object()),
        contact_object_list=["mug", "bowl", "table", "banana"],
    )
    fake_cfg.create_contact_sensors(env_cfg)
    assert env_cfg.contact_object_list == ["mug", "table"]
    assert seen == [["mug", "table"]]


def test_pool_replaces_worker_after_independent_scene_initialization_fails(monkeypatch):
    """Drive the HTTP and worker RPC paths with a simulator that fails once."""
    builds = []
    allow_scene_failure = Event()

    def build_scene(cfg):
        builds.append(cfg)
        if len(builds) == 1:
            assert allow_scene_failure.wait(timeout=5.0)
            raise ValueError("injected scene initialization failure")
        lane = SimpleNamespace(
            cfg=SimpleNamespace(episode_length_s=10), step_dt=0.05, reset=lambda _: None
        )
        return SimpleNamespace(
            lanes=[lane] * cfg.scene.num_envs, close=lambda: None, scene=None
        )

    def configure_scene(*args, num_envs, **kwargs):
        return SimpleNamespace(
            scene=SimpleNamespace(num_envs=num_envs),
            instruction="Put a banana in the bowl.",
        )

    def make_facade(*args, slot_id, effective_slots, **kwargs):
        env = NativeScene()
        env.slot_id = slot_id
        env.effective_slots = effective_slots
        return env

    modules = {
        "cv2": {},
        "torch": {
            "Tensor": type("Tensor", (), {}),
            "cuda": SimpleNamespace(is_available=lambda: False),
        },
        "isaaclab.app": {
            "AppLauncher": lambda **_: SimpleNamespace(
                app=SimpleNamespace(close=lambda: None)
            )
        },
        "robolab.constants": {"set_output_dir": lambda _: None},
        "robolab.core.environments.config": {"parse_env_cfg": configure_scene},
        "robolab.core.environments.runtime": {"create_env": None},
        "robolab.core.environments.independent": {"IndependentRoboLab": build_scene},
        "robolab.registrations.droid.auto_env_registrations_abs_ik": {
            "auto_register_droid_abs_ik_envs": lambda **_: None
        },
    }
    for name, attributes in modules.items():
        module = ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)

    monkeypatch.setenv("OMNI_KIT_ACCEPT_EULA", "Y")
    monkeypatch.setenv("RPENT_ROBOLAB_INDEPENDENT_PHYSX", "1")
    monkeypatch.setenv("RPENT_RENDER_QUALITY", "fast")
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    monkeypatch.setattr(episode_server, "_install_contact_object_guard", lambda: None)
    monkeypatch.setattr(
        episode_server, "_resolve_robolab_instruction", lambda x, **_: x
    )
    monkeypatch.setattr(episode_server, "RoboLabEpisodeEnvFacade", make_facade)

    async def scenario():
        from robots.rl.pool import manager as manager_module

        manager = SimPoolManager(
            environment="robolab",
            gpus=[],
            num_workers=1,
            sim_python=sys.executable,
            sam3_endpoint=None,
            slots_per_worker=8,
        )
        workers = []
        allow_replacement = asyncio.Event()
        replacing = asyncio.Event()

        class Process:
            def __init__(self, command, **kwargs):
                self.result = None
                args = _build_worker_parser().parse_args(command[3:])
                self.task = asyncio.create_task(asyncio.to_thread(self.run, args))
                workers.append(self)

            def run(self, args):
                try:
                    _run_worker(args)
                except Exception:
                    self.result = 1
                    raise
                else:
                    self.result = 0

            def poll(self):
                return self.result

            def kill(self):
                pass  # The manager closed this worker's socket.

            def wait(self, timeout):
                return self.result

        async def spawn_process(gpu, **kwargs):
            if workers:
                replacing.set()
                await allow_replacement.wait()
            return await spawn_worker(gpu, **kwargs)

        spawn_worker = manager._spawn_worker
        monkeypatch.setattr(manager_module.subprocess, "Popen", Process)
        monkeypatch.setattr(manager, "_spawn_worker", spawn_process)
        try:
            await manager.start()
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=create_app(manager)),
                base_url="http://test",
            ) as client:
                request = {"task": {"task_name": "BananaInBowlTask", "seed": 1}}

                async def wait_for_pending_opens():
                    while (await client.get("/health")).json()["active_sessions"] < 2:
                        await asyncio.sleep(0.01)

                pending = asyncio.gather(
                    client.post("/sessions/open", json=request),
                    client.post("/sessions/open", json=request),
                )
                try:
                    await asyncio.wait_for(wait_for_pending_opens(), 3.0)
                finally:
                    allow_scene_failure.set()
                for failed in await asyncio.wait_for(pending, 3.0):
                    assert failed.status_code == 500
                    assert (
                        "injected scene initialization failure"
                        in failed.json()["detail"]
                    )
                await asyncio.wait_for(replacing.wait(), 3.0)
                health = (await client.get("/health")).json()
                assert health["workers_total"] == health["workers_idle"] == 0
                assert health["oom_retries"] == health["oom_failures"] == 0

                allow_replacement.set()
                opened = await asyncio.wait_for(
                    client.post("/sessions/open", json=request), 2.0
                )
                assert opened.status_code == 200, opened.text
                assert opened.json()["effective_slots"] == 8
                assert len(opened.json()["images_b64"]) == 2
                assert len(builds) == len(workers) == 2
                health = (await client.get("/health")).json()
                assert health["workers_total"] == 8
                assert health["workers_idle"] == 7
                assert health["active_sessions"] == 1
        finally:
            await manager.shutdown()
            allow_replacement.set()
            await asyncio.wait_for(
                asyncio.gather(*(worker.task for worker in workers)), 2.0
            )

    asyncio.run(scenario())
