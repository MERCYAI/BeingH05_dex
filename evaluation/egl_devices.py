"""Resolve EGL indices to GPU UUIDs without allocating a rendering context."""
import ctypes
import csv
import io
import json
import os
from pathlib import Path
import re
import subprocess
import uuid


def normalize_pci(value):
    """Use the same full PCI domain/bus/device/function identity for both APIs."""
    match = re.fullmatch(r'([0-9a-fA-F]{4,8}):([0-9a-fA-F]{2}):([0-9a-fA-F]{2})\.([0-7])', value.strip())
    if match is None:
        raise ValueError('Invalid PCI bus identity: ' + value)
    domain, bus, device, function = (int(part, 16) for part in match.groups())
    return f'{domain:08x}:{bus:02x}:{device:02x}.{function:x}'


def pci_uuid_map(rows):
    result = {}
    for gpu_uuid, pci in rows:
        gpu_uuid, pci = gpu_uuid.strip(), normalize_pci(pci)
        if not gpu_uuid.startswith('GPU-') or pci in result or gpu_uuid in result.values():
            raise RuntimeError('NVIDIA PCI/UUID identities are missing or ambiguous')
        result[pci] = gpu_uuid
    if not result:
        raise RuntimeError('NVIDIA reported no GPU PCI identities')
    return result


def drm_pci(drm_path, sysfs_root=Path('/sys/class/drm')):
    if re.fullmatch(r'/dev/dri/(?:card\d+|renderD\d+)', drm_path) is None:
        raise ValueError('Unexpected EGL DRM node path: ' + drm_path)
    # The sysfs link identifies the PCI device; the card/render numbering does not.
    device = (Path(sysfs_root) / Path(drm_path).name / 'device').resolve(strict=True)
    return normalize_pci(device.name)


def drm_identity(paths, by_pci):
    matches = []
    for path in dict.fromkeys(paths):
        try:
            pci = drm_pci(path)
        except (OSError, ValueError):
            continue
        if pci in by_pci:
            matches.append({'gpu_uuid': by_pci[pci], 'pci_bus_id': pci,
                            'drm_path': path, 'mapping': 'drm_sysfs_pci'})
    if len({row['gpu_uuid'] for row in matches}) > 1:
        raise RuntimeError('EGL primary/render nodes resolve to different NVIDIA GPUs')
    return matches[0] if matches else None


class CUDAUUID:
    """Query a CUdevice handle returned by EGL; do not assume it is an ordinal."""
    class Value(ctypes.Structure):
        _fields_ = [('bytes', ctypes.c_ubyte * 16)]

    def __init__(self):
        self.cuda = ctypes.CDLL('libcuda.so.1')
        self.cuda.cuInit.argtypes = [ctypes.c_uint]
        self.cuda.cuInit.restype = ctypes.c_int
        if self.cuda.cuInit(0) != 0:
            raise RuntimeError('CUDA device enumeration failed')
        self.get_uuid = getattr(self.cuda, 'cuDeviceGetUuid_v2', None)
        if self.get_uuid is None:
            self.get_uuid = self.cuda.cuDeviceGetUuid
        self.get_uuid.argtypes = [ctypes.POINTER(self.Value), ctypes.c_int]
        self.get_uuid.restype = ctypes.c_int

    def __call__(self, handle):
        value = self.Value()
        if not 0 <= handle <= 2**31 - 1 or self.get_uuid(ctypes.byref(value), handle) != 0:
            raise RuntimeError('Could not obtain a UUID for the EGL CUDA device handle')
        return 'GPU-' + str(uuid.UUID(bytes=bytes(value.bytes)))


def enumerate_devices():
    # Run in an isolated subprocess; EGL's CUDA indices refer to unfiltered CUDA.
    os.environ.pop('CUDA_VISIBLE_DEVICES', None)
    os.environ.pop('CUDA_DEVICE_ORDER', None)
    os.environ['PYOPENGL_PLATFORM'] = 'egl'
    from mujoco.egl import egl_ext as EGL
    query_address = EGL.eglGetProcAddress('eglQueryDeviceAttribEXT')
    query = (ctypes.CFUNCTYPE(ctypes.c_uint, ctypes.c_void_p, ctypes.c_int,
                             ctypes.POINTER(ctypes.c_ssize_t))(query_address)
             if query_address else None)
    string_address = EGL.eglGetProcAddress('eglQueryDeviceStringEXT')
    if not string_address:
        raise RuntimeError('EGL device string queries are unavailable')
    query_string = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int)(string_address)
    rows = subprocess.run(['nvidia-smi', '--query-gpu=uuid,pci.bus_id',
                           '--format=csv,noheader,nounits'],
                          capture_output=True, text=True, check=True, timeout=15)
    by_pci = pci_uuid_map(csv.reader(io.StringIO(rows.stdout)))
    devices, diagnostics = [], []
    cuda_uuid = None
    for index, device in enumerate(EGL.eglQueryDevicesEXT()):
        extensions = (query_string(device, 0x3055) or b'').decode().split()  # EGL_EXTENSIONS
        if 'EGL_MESA_device_software' in extensions:
            diagnostics.append({'egl_index': index, 'reason': 'software_renderer_rejected'})
            continue
        paths = []
        for extension, attribute in (('EGL_EXT_device_drm', 0x3233),
                                     ('EGL_EXT_device_drm_render_node', 0x3377)):
            if extension in extensions:
                path = query_string(device, attribute)
                if path:
                    paths.append(path.decode())
        identity = drm_identity(paths, by_pci)
        if 'EGL_NV_device_cuda' in extensions and query is not None:
            handle = ctypes.c_ssize_t()
            if query(device, 0x323A, ctypes.byref(handle)):
                cuda_uuid = cuda_uuid or CUDAUUID()
                value = cuda_uuid(handle.value)
                if value not in by_pci.values() or (identity and value != identity['gpu_uuid']):
                    raise RuntimeError('EGL CUDA and NVIDIA/DRM GPU identities disagree')
                identity = dict(identity or {}, gpu_uuid=value, cuda_device_handle=handle.value,
                                mapping='egl_cuda_uuid' if identity is None else 'egl_cuda_uuid_and_drm_pci')
        if identity is not None:
            devices.append(dict(identity, egl_index=index))
        else:
            diagnostics.append({'egl_index': index, 'extensions': extensions, 'drm_paths': paths})
    if not devices or len({d['gpu_uuid'] for d in devices}) != len(devices):
        raise RuntimeError('EGL GPU identity mapping is incomplete or ambiguous: '
                           + json.dumps({'mapped': devices, 'unmapped': diagnostics}))
    return devices


if __name__ == '__main__':
    print(json.dumps(enumerate_devices()))
