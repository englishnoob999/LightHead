"""Hardware-label detection without CUDA or NVML initialization."""
import subprocess
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from .platform import detect_gpu_names,platform_label


class PlatformTests(TestCase):
    def test_names_and_existing_labels(self):
        def run(command,**kwargs):
            names={"0":"NVIDIA L40S","GPU-gb10":"NVIDIA GB10"}
            return SimpleNamespace(stdout=names[command[command.index("-i")+1]]+"\n")
        with patch("lighthead.research.platform.subprocess.run",side_effect=run) as query:
            result=detect_gpu_names(["0","GPU-gb10"])
            self.assertEqual(result,["L40S","GB10"])
            self.assertEqual(platform_label(["L40S","L40S"]),"L40S")
            self.assertEqual(platform_label(result),"L40S + GB10")
            self.assertEqual(query.call_count,2)

    def test_no_driver_or_ambiguous_name_is_unknown(self):
        with patch("lighthead.research.platform.subprocess.run",side_effect=FileNotFoundError):
            self.assertEqual(detect_gpu_names(["0"]),["Unknown"])
        with patch("lighthead.research.platform.subprocess.run",return_value=SimpleNamespace(stdout="N/A\n")):
            self.assertEqual(detect_gpu_names(["0"]),["Unknown"])
