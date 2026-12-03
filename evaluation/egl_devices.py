"""Resolve EGL indices to GPU UUIDs without allocating a rendering context."""
import ctypes
import json
import os
import uuid


def enumerate_devices():
    # Run in an isolated subprocess; EGL's CUDA indices refer to unfiltered CUDA.
    os.environ.pop('CUDA_VISIBLE_DEVICES', None)
    os.environ.pop('CUDA_DEVICE_ORDER', None)
    os.environ['PYOPENGL_PLATFORM'] = 'egl'
    from mujoco.egl import egl_ext as EGL
    query = ctypes.CFUNCTYPE(ctypes.c_uint, ctypes.c_void_p, ctypes.c_int,
                             ctypes.POINTER(ctypes.c_ssize_t))(
        EGL.eglGetProcAddress('eglQueryDeviceAttribEXT'))
    cuda = ctypes.CDLL('libcuda.so.1')
    if cuda.cuInit(0) != 0:
        raise RuntimeError('CUDA device enumeration failed')
    get_uuid = getattr(cuda, 'cuDeviceGetUuid_v2', cuda.cuDeviceGetUuid)
    devices = []
    for index, device in enumerate(EGL.eglQueryDevicesEXT()):
        ordinal = ctypes.c_ssize_t(-1)
        if not query(device, 0x323A, ctypes.byref(ordinal)) or ordinal.value < 0:
            continue
        cuda_device = ctypes.c_int()
        raw_uuid = (ctypes.c_ubyte * 16)()
        if (cuda.cuDeviceGet(ctypes.byref(cuda_device), ordinal.value) != 0
                or get_uuid(ctypes.byref(raw_uuid), cuda_device) != 0):
            raise RuntimeError('Could not associate EGL device with a CUDA UUID')
        devices.append({'egl_index': index, 'cuda_ordinal': ordinal.value,
                        'gpu_uuid': 'GPU-' + str(uuid.UUID(bytes=bytes(raw_uuid)))})
    if not devices or len({d['gpu_uuid'] for d in devices}) != len(devices):
        raise RuntimeError('EGL GPU identity mapping is incomplete or ambiguous')
    return devices


if __name__ == '__main__':
    print(json.dumps(enumerate_devices()))
