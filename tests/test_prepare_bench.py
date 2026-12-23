import importlib.util
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

spec = importlib.util.spec_from_file_location(
    "prepare_bench", Path(__file__).resolve().parents[1] / "scripts" / "prepare_bench.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


class PrepareBenchTest(unittest.TestCase):
    def test_release_extra_only(self):
        reqs = bench.bench_requirements([
            "torch==2.14", "datasets>=3; extra == 'bench'",
            "pytest; extra == 'test'", "pandas>=2; extra == 'bench'",
        ])
        self.assertEqual([str(r) for r in reqs], ["datasets>=3", "pandas>=2"])

    def test_protect_gpu_stack(self):
        dists = [
            SimpleNamespace(metadata={"Name": "Torch"}, version="2.14.0+cu130"),
            SimpleNamespace(metadata={"Name": "nvidia-cublas-cu13"}, version="13.0"),
            SimpleNamespace(metadata={"Name": "pandas"}, version="3.0"),
        ]
        self.assertEqual(bench.protected_constraints(dists),
                         "nvidia-cublas-cu13==13.0\ntorch==2.14.0+cu130\n")

    def test_download_once_and_validate(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "spec_bench.jsonl"
            with patch.dict(bench.os.environ, {"LIGHTHEAD_BENCH_OFFLINE": "0"}):
                with patch.object(bench, "urlopen", return_value=io.BytesIO(b'{"turns":["hello"]}\n')) as load:
                    bench.prepare_dataset(path)
                    load.assert_called_once_with(bench.SPEC_URL, timeout=60)
                with patch.object(bench, "urlopen", side_effect=AssertionError("redownload")):
                    bench.prepare_dataset(path)
            self.assertEqual(bench.validate_dataset(path), 1)

    def test_offline_and_invalid(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "spec_bench.jsonl"
            with patch.dict(bench.os.environ, {"LIGHTHEAD_BENCH_OFFLINE": "1"}):
                with self.assertRaises(RuntimeError):
                    bench.prepare_dataset(path)
            with patch.dict(bench.os.environ, {"LIGHTHEAD_BENCH_OFFLINE": "0"}):
                with patch.object(bench, "urlopen", return_value=io.BytesIO(b'bad')):
                    with self.assertRaises(ValueError):
                        bench.prepare_dataset(path)
            self.assertFalse(path.exists())
            self.assertFalse(list(path.parent.iterdir()))


if __name__ == "__main__":
    unittest.main()
