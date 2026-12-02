"""Local regression tests for the TBLite gateway evaluation path."""

import asyncio
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import run_eval as runner
from gateway_agent import GatewayAgent
from gateway_env import LiteRegistryEnvironment


class GatewayTests(unittest.IsolatedAsyncioTestCase):
    async def test_async_model_affinity_is_per_trial(self):
        with tempfile.TemporaryDirectory() as tmp:

            def agent():
                return GatewayAgent(
                    logs_dir=Path(tmp),
                    model_name="hosted_vllm/test",
                )

            first = agent()
            with patch("gateway_agent.litellm.acompletion", new_callable=AsyncMock) as call:
                for trial in (first, first, agent()):
                    await trial._query_with_retry("hosted_vllm/test", [])
            calls = [args.kwargs for args in call.await_args_list]
            self.assertEqual(calls[0]["extra_headers"], calls[1]["extra_headers"])
            self.assertNotEqual(calls[0]["extra_headers"], calls[2]["extra_headers"])

    async def test_direct_sglang(self):
        url = "http://sglang:30000/v1"
        with tempfile.TemporaryDirectory() as tmp:
            agent = GatewayAgent(logs_dir=Path(tmp), model_name="hosted_vllm/test", direct_sglang_url=url)
            with patch("gateway_agent.litellm.acompletion", new_callable=AsyncMock) as call:
                await agent._query_with_retry("hosted_vllm/test", [])
            self.assertEqual(call.await_args.kwargs["api_base"], url)
            self.assertNotIn("extra_headers", call.await_args.kwargs)

            root = Path(tmp)
            manifest = root / "tasks.json"
            manifest.write_text('{"task": {}}')
            cli = ["run", "--gateway", "http://gateway", "--model", "test", "--sglang-url", url, "--manifest", str(manifest), "--output", str(root / "job"), "--attempts", "1"]

            async def harbor(argv, env):
                self.assertIn(f"direct_sglang_url={url}", argv)
                self.assertEqual(env["OPENAI_BASE_URL"], url)
                self.assertEqual(env["PODMAN_GATEWAY"], "http://gateway")

            with patch.object(sys, "argv", cli), patch.object(runner, "run_harbor", harbor), patch.object(runner, "read_scores", return_value=({"task": [1]}, [])), contextlib.redirect_stdout(io.StringIO()):
                await runner.main()

    async def test_long_script_and_natural_exit_124(self):
        class ShellSession:
            async def execute(self, command, stdin=None, **kwargs):
                self.launcher_length = len(command)
                proc = await asyncio.create_subprocess_exec(
                    "bash",
                    "-c",
                    command,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                out, err = await proc.communicate(stdin.encode())
                return SimpleNamespace(
                    stdout=out.decode(),
                    stderr=err.decode(),
                    exit_code=proc.returncode,
                    timed_out=False,
                )

        env = LiteRegistryEnvironment.__new__(LiteRegistryEnvironment)
        env.session = ShellSession()
        env.workdir = "/tmp"
        env.task_env_config = SimpleNamespace(env={}, user=None)
        with (
            patch.object(env, "_resolve_user", return_value=None),
            patch.object(env, "_merge_env", return_value={}),
        ):
            result = await env.exec("echo ok\n#" + "x" * 17000 + "\nexit 124", timeout_sec=20)
        self.assertLess(env.session.launcher_length, 16384)
        self.assertEqual((result.stdout, result.return_code, result.timed_out), ("ok\n", 124, False))

    async def test_local_shards_and_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "tasks.json"
            manifest.write_text(json.dumps(dict.fromkeys(["one", "two", "three"], {})))
            output = root / "job"
            batches = {}

            def write_result(job, name, i, graded):
                trial = job / f"{name}-{i}"
                trial.mkdir(parents=True)
                (trial / "config.json").write_text("{}")
                result = {"task_name": name}
                if graded:
                    result["verifier_result"] = {"rewards": {"reward": int(i == 0)}}
                (trial / "result.json").write_text(json.dumps(result))

            async def fake_harbor(args, env):
                self.assertEqual(env["OPENAI_BASE_URL"], "http://gateway/v1")
                if args[0] == "run":
                    job = output / args[args.index("--job-name") + 1]
                    names = [v for k, v in zip(args, args[1:]) if k == "--include-task-name"]
                    batches[job.name] = names
                    for name in names:
                        for i in range(5):
                            write_result(job, name, i, graded=(name, i) != ("two", 3))
                else:
                    job = Path(args[args.index("--job-path") + 1])
                    self.assertFalse((job / "two-3").exists())
                    write_result(job, "two", 3, True)

            cli = [
                "run",
                "--gateway",
                "http://gateway",
                "--model",
                "model",
                "--manifest",
                str(manifest),
                "--output",
                str(output),
                "--shards",
                "2",
            ]
            with (
                patch.object(sys, "argv", cli),
                patch.object(runner, "run_harbor", fake_harbor),
            ):
                with contextlib.redirect_stdout(io.StringIO()):
                    await runner.main()
            self.assertEqual(batches, {"shard-0": ["one", "two"], "shard-1": ["three"]})
            scores = json.loads((output / "metrics.json").read_text())["pass_at_k"]
            self.assertAlmostEqual(scores["1"], 0.2)
            self.assertEqual(scores["5"], 1.0)
            self.assertEqual(len(list((output / "ungraded").glob("*/two-3"))), 1)
