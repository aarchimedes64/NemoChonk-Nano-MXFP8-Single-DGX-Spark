import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
REVISION = "734979ee6f2e51b194a223139ce58b00f7a6dde2"


class RecipeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="spark recipe ")
        self.addCleanup(self.tmp.cleanup)
        self.repo = Path(self.tmp.name) / "checkout with spaces"
        shutil.copytree(ROOT, self.repo, ignore=shutil.ignore_patterns(".git", ".env", "__pycache__"))
        self.bin = Path(self.tmp.name) / "bin"
        self.bin.mkdir()
        self.env = dict(os.environ, HF_TOKEN="", API_KEY="")
        for key in ("IMAGE", "BIND", "PORT", "MAX_MODEL_LEN", "MAX_NUM_SEQS",
                    "MAX_NUM_BATCHED_TOKENS",
                    "GPU_MEMORY_UTILIZATION", "KV_CACHE_DTYPE", "MTP_TOKENS",
                    "DISABLE_FLASHINFER_AUTOTUNE",
                    "LANGUAGE_MODEL_ONLY", "MXFP8_LINEAR_BACKEND",
                    "ONLINE_MXFP8", "MXFP8_LM_HEAD",
                    "MODEL_REVISION", "MODEL",
                    "VLLM_ENGINE_READY_TIMEOUT_S",
                    "BASE_IMAGE", "FORK_REPOSITORY", "FORK_COMMIT",
                    "PRECOMPILED_WHEEL_COMMIT", "INSTALL_MODE",
                    "TORCH_CUDA_ARCH_LIST",
                    "HF_CACHE", "VLLM_CACHE", "FLASHINFER_CACHE", "TRITON_CACHE",
                    "TORCH_CACHE"):
            self.env.pop(key, None)
        self.env["PATH"] = str(self.bin) + os.pathsep + self.env["PATH"]
        self.capture = Path(self.tmp.name) / "capture.jsonl"
        self.env["CAPTURE"] = str(self.capture)

    def executable(self, name, body):
        path = self.bin / name
        path.write_text("#!" + sys.executable + "\n" + body)
        path.chmod(0o755)

    def recorder(self, name):
        self.executable(
            name,
            "import json, os, sys\n"
            "args = sys.argv[1:]\n"
            "with open(os.environ['CAPTURE'], 'a') as f:\n"
            "    f.write(json.dumps(args) + '\\n')\n"
            "if 'ps' in args and '--quiet' in args:\n"
            "    print('fakecontainer')\n"
            "if args[:2] == ['image', 'inspect']:\n"
            "    sys.exit(1)\n",
        )

    def stub_snapshot_download(self):
        snapshot = Path(self.tmp.name) / "resolved snapshot"
        snapshot.mkdir()
        self.env["SNAPSHOT"] = str(snapshot)
        self.executable(
            "python3",
            "import os, sys\n"
            "from pathlib import Path\n"
            "sys.stdin.read()\n"
            "Path(os.environ['SNAPSHOT']).mkdir(exist_ok=True)\n"
            "Path(os.environ['SNAPSHOT_PATH_FILE']).write_text(os.environ['SNAPSHOT'])\n",
        )
        return snapshot

    def run_script(self, script, *args):
        return subprocess.run(["bash", str(self.repo / script), *args], env=self.env,
                              cwd=self.tmp.name, text=True, capture_output=True, check=True)

    def calls(self):
        return [json.loads(line) for line in self.capture.read_text().splitlines()]

    def config(self):
        return json.loads(subprocess.check_output(
            ["docker", "compose", "--project-directory", str(self.repo), "--env-file",
             str(self.repo / ".env.sample"), "-f", str(self.repo / "compose.yaml"),
             "config", "--format", "json"], env=self.env, text=True))

    def parsed_serve_args(self, args):
        flags = {"--enable-prefix-caching", "--enable-auto-tool-choice",
                 "--disable-flashinfer-autotune", "--language-model-only"}
        actual = {}
        pos = 2
        while pos < len(args):
            key = args[pos]
            self.assertNotIn(key, actual)
            if key in flags:
                actual[key] = None
                pos += 1
            else:
                actual[key] = args[pos + 1]
                pos += 2
        return actual

    def test_spark_command_parity(self):
        self.recorder("vllm")
        snapshot = self.stub_snapshot_download()
        self.run_script("scripts/serve.sh")
        args = self.calls()[0]
        self.assertEqual(args[:2], ["serve", str(snapshot)])
        expected = {
            "--host": "0.0.0.0", "--port": "8888", "--revision": REVISION,
            "--tokenizer-mode": "mistral", "--config-format": "mistral",
            "--load-format": "mistral",
            "--tensor-parallel-size": "1", "--max-model-len": "524288",
            "--max-num-seqs": "8", "--gpu-memory-utilization": "0.75",
            "--kv-cache-dtype": "bfloat16",
            "--reasoning-parser": "mistral", "--tool-call-parser": "mistral",
            "--served-model-name": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
            "--speculative-config": '{"method":"mtp","num_speculative_tokens":1}',
            "--kernel-config.linear_backend_per_quant": '{"mxfp8":"b12x"}',
        }
        flags = {"--enable-prefix-caching", "--enable-auto-tool-choice",
                 "--disable-flashinfer-autotune"}
        actual = self.parsed_serve_args(args)
        self.assertEqual(actual, dict(expected, **{flag: None for flag in flags}))
        result = self.run_script("scripts/serve.sh")
        self.assertIn("Variant B:", result.stdout)

    def test_serving_overrides_and_key_with_spaces(self):
        self.recorder("vllm")
        snapshot = self.stub_snapshot_download()
        self.env.update(API_KEY="test key $literal", PORT="9000", MAX_NUM_SEQS="2",
                        MAX_NUM_BATCHED_TOKENS="8192",
                        MTP_TOKENS="0",
                        DISABLE_FLASHINFER_AUTOTUNE="0", LANGUAGE_MODEL_ONLY="1",
                        MXFP8_LINEAR_BACKEND="auto",
                        ONLINE_MXFP8="0", MXFP8_LM_HEAD="0",
                        MODEL_REVISION="main", KV_CACHE_DTYPE="fp8")
        result = self.run_script("scripts/serve.sh")
        args = self.calls()[0]
        parsed = self.parsed_serve_args(args)
        self.assertEqual(args[1], str(snapshot))
        self.assertEqual(parsed["--port"], "9000")
        self.assertEqual(parsed["--max-num-seqs"], "2")
        self.assertEqual(parsed["--max-num-batched-tokens"], "8192")
        self.assertEqual(parsed["--revision"], "main")
        self.assertEqual(parsed["--kv-cache-dtype"], "bfloat16")
        self.assertEqual(parsed["--served-model-name"],
                         "mistralai/NemoChonk-Nano-95B-A7B-Preview")
        self.assertIsNone(parsed["--language-model-only"])
        self.assertNotIn("--speculative-config", parsed)
        self.assertNotIn("--disable-flashinfer-autotune", parsed)
        self.assertNotIn("--kernel-config.linear_backend_per_quant", parsed)
        self.assertEqual(args[-2:], ["--api-key", "test key $literal"])
        self.assertIn("Stock BF16", result.stdout)

    def test_variant_a_keeps_bf16_lm_head(self):
        self.recorder("vllm")
        self.stub_snapshot_download()
        self.env.update(ONLINE_MXFP8="1", MXFP8_LM_HEAD="0")
        result = self.run_script("scripts/serve.sh")
        self.assertIn("Variant A:", result.stdout)

    def test_local_checkpoint_directory_skips_hub_resolve(self):
        self.recorder("vllm")
        local = Path(self.tmp.name) / "local checkpoint"
        local.mkdir()
        self.env["MODEL"] = str(local)
        self.executable("python3", "import sys\nsys.exit('hub resolve should not run')\n")
        self.run_script("scripts/serve.sh")
        args = self.calls()[0]
        parsed = self.parsed_serve_args(args)
        self.assertEqual(args[:2], ["serve", str(local)])
        self.assertNotIn("--served-model-name", parsed)

    def test_compose_environment_and_persistence(self):
        service = self.config()["services"]["vllm"]
        env = service["environment"]
        expected = {
            "MODEL": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
            "MODEL_REVISION": REVISION,
            "MAX_MODEL_LEN": "524288",
            "MAX_NUM_SEQS": "8",
            "GPU_MEMORY_UTILIZATION": "0.75",
            "KV_CACHE_DTYPE": "bfloat16",
            "MTP_TOKENS": "1",
            "DISABLE_FLASHINFER_AUTOTUNE": "1",
            "LANGUAGE_MODEL_ONLY": "0",
            "MXFP8_LINEAR_BACKEND": "b12x",
            "ONLINE_MXFP8": "1",
            "MXFP8_LM_HEAD": "1",
            "VLLM_ENGINE_READY_TIMEOUT_S": "1800",
        }
        self.assertEqual({key: env[key] for key in expected}, expected)
        self.assertEqual(service["image"], "nemochonk-nano-spark:preview")
        self.assertEqual(service["restart"], "unless-stopped")
        self.assertEqual(service["network_mode"], "host")
        self.assertEqual(service["ipc"], "host")
        self.assertTrue(service["init"])
        self.assertEqual(service["gpus"][0]["count"], -1)
        self.assertEqual({v["target"] for v in service["volumes"]}, {
            "/root/.cache/huggingface", "/root/.cache/vllm", "/root/.cache/flashinfer",
            "/root/.triton", "/root/.cache/torch", "/opt/recipe/serve.sh"})
        script = next(v for v in service["volumes"] if v["target"] == "/opt/recipe/serve.sh")
        self.assertTrue(script["read_only"])
        self.assertIn(service["healthcheck"]["start_period"],
                      (3600000000000, "1h0m0s", "60m0s", "3600s"))

    def test_compose_build_pins(self):
        service = self.config()["services"]["vllm"]
        args = service["build"]["args"]
        self.assertEqual(args["FORK_COMMIT"], "16916ca8d880553d3fa46e40715654c1b6d2f2c3")
        self.assertEqual(args["PRECOMPILED_WHEEL_COMMIT"],
                         "5443de9e975463966b139b7d0432f074b3f0cfc2")
        self.assertEqual(args["INSTALL_MODE"], "source")
        self.assertEqual(args["TORCH_CUDA_ARCH_LIST"], "12.1")
        dockerfile = (ROOT / "docker" / "Dockerfile").read_text()
        patch = (ROOT / "docker" / "sm12x-gb10.patch").read_text()
        online = (ROOT / "docker" / "online-mxfp8.patch").read_text()
        self.assertIn("git apply --verbose -p0 /tmp/sm12x-gb10.patch", dockerfile)
        self.assertIn("git apply --verbose -p0 /tmp/online-mxfp8.patch", dockerfile)
        self.assertIn("ARG INSTALL_MODE=source", dockerfile)
        self.assertIn("libdw-dev", dockerfile)
        self.assertIn("is_device_capability_family(120)", patch)
        self.assertIn("capability.major in (9, 10, 12)", patch)
        self.assertIn("VLLM_ML5_ONLINE_MXFP8", online)
        self.assertIn("VLLM_ML5_MXFP8_LM_HEAD", online)
        self.assertIn("logits_mxfp8", online)

    def test_compose_shell_overrides(self):
        self.env.update(PORT="9001", API_KEY="test-key", HF_CACHE="/tmp/custom-cache",
                        GPU_MEMORY_UTILIZATION="0.68", MTP_TOKENS="3")
        service = self.config()["services"]["vllm"]
        self.assertEqual(service["environment"]["PORT"], "9001")
        self.assertEqual(service["environment"]["API_KEY"], "test-key")
        self.assertEqual(service["environment"]["GPU_MEMORY_UTILIZATION"], "0.68")
        self.assertEqual(service["environment"]["MTP_TOKENS"], "3")
        volume = next(v for v in service["volumes"] if v["target"] == "/root/.cache/huggingface")
        self.assertEqual(volume["source"], "/tmp/custom-cache")

    def test_dry_run_never_launches_or_prints_tokens(self):
        self.recorder("docker")
        self.env.update(HF_TOKEN="hf_test_secret", API_KEY="test_secret")
        result = self.run_script("start.sh", "--no-launch")
        self.assertNotIn("hf_test_secret", result.stdout + result.stderr)
        self.assertNotIn("test_secret", result.stdout + result.stderr)
        self.assertEqual(self.calls()[-1][-2:], ["config", "--quiet"])
        self.assertFalse(any(args[-3:] == ["up", "--detach", "vllm"] for args in self.calls()))
        self.assertEqual((self.repo / ".env").stat().st_mode & 0o777, 0o600)

    def test_detached_start_and_explicit_pull(self):
        self.recorder("docker")
        self.executable("uname", "import sys\nprint('Linux' if sys.argv[1] == '-s' else 'aarch64')\n")
        self.run_script("start.sh")
        self.assertEqual(self.calls()[-2][-2:], ["build", "vllm"])
        self.assertIn("--progress=plain", self.calls()[-2])
        self.assertEqual(self.calls()[-1][-3:], ["up", "--detach", "vllm"])
        self.assertFalse(any("pull" in args for args in self.calls()))
        self.capture.unlink()
        self.run_script("start.sh", "--pull")
        self.assertEqual(self.calls()[-2][-3:], ["build", "--pull", "vllm"])
        self.assertEqual(self.calls()[-1][-3:], ["up", "--detach", "vllm"])

    def test_lifecycle_helpers(self):
        self.recorder("docker")
        (self.repo / ".env").write_text("")
        self.run_script("stop.sh")
        self.assertEqual(self.calls()[-1][-2:], ["stop", "vllm"])
        self.run_script("logs.sh")
        self.assertEqual(self.calls()[-1][-6:], ["logs", "--follow", "--tail", "100", "--timestamps", "vllm"])
        self.run_script("status.sh")
        self.assertTrue(any(args[-2:] == ["ps", "--all"] for args in self.calls()))
        self.assertEqual(self.calls()[-1][-5:], ["logs", "--tail", "20", "--timestamps", "vllm"])


if __name__ == "__main__":
    unittest.main()
