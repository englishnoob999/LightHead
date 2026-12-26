"""Visible CUDA-device detection, architecture-aware defaults and fail-closed checks."""
import argparse, json, os


def profile(capability, sm_count, name='', total_memory=0):
    major, minor = capability
    if major < 8:
        raise RuntimeError(f'Compute capability {major}.{minor} is outside the supported test range (SM80+).')
    # Preserve the reference Ada configuration; other GPU sizes get a conservative
    # SM-scaled persistent-grid starting point, not a claimed optimal configuration.
    ctas = 512 if (major,minor)==(8,9) else max(128,min(1024,128*round(4*sm_count/128)))
    return dict(name=name, capability=[major,minor], architecture=f'{major}.{minor}',
                multiprocessors=sm_count, total_memory=total_memory, refinement_ctas=ctas,
                refinement_warps=4, family={8:'Ampere/Ada',9:'Hopper',10:'Blackwell',12:'Blackwell'}.get(major,'unverified'),
                tested_family=(major,minor)==(8,9) and "L40S" in name.upper())


def theoretical_memory_bandwidth_bytes(clock_khz, bus_width_bits):
    """NVIDIA DDR peak bandwidth in decimal bytes/s, not a benchmark."""
    if clock_khz<=0 or bus_width_bits<=0:return None
    return 2.*clock_khz*1000.*bus_width_bits/8.


def cuda_peak_memory_bandwidth_bytes(device_index):
    """Read the CUDA-visible device's rated clock/bus attributes once.

    No GPU kernel, context switch, synchronization, or benchmark is needed.
    Missing/unsupported attributes return None rather than an invented value.
    """
    import ctypes as c
    try:
        driver=c.CDLL('libcuda.so.1')
        driver.cuInit.argtypes=[c.c_uint];driver.cuInit.restype=c.c_int
        driver.cuDeviceGet.argtypes=[c.POINTER(c.c_int),c.c_int];driver.cuDeviceGet.restype=c.c_int
        driver.cuDeviceGetAttribute.argtypes=[c.POINTER(c.c_int),c.c_int,c.c_int];driver.cuDeviceGetAttribute.restype=c.c_int
        device=c.c_int();clock=c.c_int();bus=c.c_int()
        if driver.cuInit(0)!=0 or driver.cuDeviceGet(c.byref(device),int(device_index))!=0:return None
        # CUDA driver API: MEMORY_CLOCK_RATE (kHz), GLOBAL_MEMORY_BUS_WIDTH (bits).
        if driver.cuDeviceGetAttribute(c.byref(clock),36,device.value)!=0:return None
        if driver.cuDeviceGetAttribute(c.byref(bus),37,device.value)!=0:return None
        return theoretical_memory_bandwidth_bytes(clock.value,bus.value)
    except (OSError,AttributeError,TypeError,ValueError):
        return None


def detect(require_conditional=False, tensor_parallel_size=1):
    import torch
    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable; check GPU container configuration')
    if torch.cuda.device_count()!=tensor_parallel_size: raise RuntimeError(f'TP{tensor_parallel_size} requires exactly {tensor_parallel_size} visible CUDA devices; set CUDA_VISIBLE_DEVICES or Compose device selection')
    p=torch.cuda.get_device_properties(0)
    result=profile(torch.cuda.get_device_capability(0),p.multi_processor_count,p.name,p.total_memory)
    result.update(torch=str(torch.__version__),cuda=torch.version.cuda,torch_arch_list=torch.cuda.get_arch_list())
    bandwidth=cuda_peak_memory_bandwidth_bytes(0)
    result['peak_memory_bandwidth_gbs']=bandwidth/1e9 if bandwidth is not None else None
    if tensor_parallel_size>1:
        devices=[profile(torch.cuda.get_device_capability(i),q.multi_processor_count,q.name,q.total_memory) for i in range(tensor_parallel_size) for q in [torch.cuda.get_device_properties(i)]]
        if any((d['name'],d['capability'],d['multiprocessors'],d['total_memory'])!=(result['name'],result['capability'],result['multiprocessors'],result['total_memory']) for d in devices):raise RuntimeError('TP2 experimental path requires identical GPU models')
        result['devices']=devices
    if require_conditional:
        graph=torch.cuda.CUDAGraph
        if not all(hasattr(graph,k) for k in ('begin_capture_to_if_node','end_capture_to_conditional_node')):
            raise RuntimeError('This PyTorch build lacks CUDA conditional graph bindings; LightHead cannot use the optimized path.')
    return result


def signature():
    p=detect()
    return {k:p[k] for k in ('name','capability','multiprocessors','total_memory','torch','cuda')}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--require-conditional',action='store_true');p.add_argument('--tensor-parallel-size',type=int,choices=[1,2],default=1);a=p.parse_args()
    print(json.dumps(detect(a.require_conditional,a.tensor_parallel_size)))

if __name__=='__main__':main()
