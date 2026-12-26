"""Read GPU names without initializing CUDA in the benchmark controller."""
import subprocess


def detect_gpu_names(devices):
    names=[]
    for device in devices:
        try:
            result=subprocess.run(
                ["nvidia-smi","-i",device,"--query-gpu=name","--format=csv,noheader,nounits"],
                capture_output=True,text=True,timeout=5,check=True)
            lines=[line.strip() for line in result.stdout.splitlines() if line.strip()]
            name=lines[0] if len(lines)==1 else ""
            if name.startswith("NVIDIA "):name=name[len("NVIDIA "):]
            if not name or name in ("N/A","[N/A]") or not name.isprintable() or "|" in name:
                name="Unknown"
        except (OSError,subprocess.SubprocessError):
            name="Unknown"
        names.append(name)
    return names


def platform_label(names):
    # No count suffix for homogeneous TP1/TP2. Preserve the historical L40S
    # and GB10 labels so an existing correctly labeled run can be resumed.
    return " + ".join(dict.fromkeys(names)) or "Unknown"


def is_auto(label):
    return label is None or label=="" or label.lower()=="auto"
