"""GPU-free tests for exact EGL DRM-to-PCI-to-UUID matching."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from egl_devices import drm_identity, drm_pci, normalize_pci, pci_uuid_map


class DRMMappingTests(unittest.TestCase):
    def test_sysfs_and_nvidia_domain_widths_match_exactly(self):
        self.assertEqual(normalize_pci('0000:AF:00.0'), normalize_pci('00000000:af:00.0'))
        self.assertNotEqual(normalize_pci('0001:af:00.0'), normalize_pci('0000:af:00.0'))

    def test_drm_number_is_not_treated_as_gpu_ordinal(self):
        by_pci = pci_uuid_map([('GPU-one', '00000000:27:00.0'), ('GPU-two', '00000000:ad:00.0')])
        with patch('egl_devices.drm_pci', return_value='00000000:ad:00.0'):
            mapped = drm_identity(['/dev/dri/card8'], by_pci)
        self.assertEqual(mapped['gpu_uuid'], 'GPU-two')
        self.assertEqual(mapped['drm_path'], '/dev/dri/card8')

    def test_sysfs_link_target_provides_the_pci_id(self):
        with patch.object(Path, 'resolve', return_value=Path('/sys/devices/pci0000:00/0000:27:00.0')) as resolve:
            self.assertEqual(drm_pci('/dev/dri/renderD128'), '00000000:27:00.0')
        resolve.assert_called_once_with(strict=True)

    def test_unknown_or_software_devices_are_not_guessed(self):
        by_pci = pci_uuid_map([('GPU-one', '00000000:27:00.0')])
        self.assertIsNone(drm_identity([], by_pci))
        with patch('egl_devices.drm_pci', return_value='00000000:28:00.0'):
            self.assertIsNone(drm_identity(['/dev/dri/card0'], by_pci))
        with self.assertRaises(ValueError):
            drm_pci('/tmp/card0')

    def test_duplicate_pci_or_disagreeing_drm_nodes_fail(self):
        with self.assertRaises(RuntimeError):
            pci_uuid_map([('GPU-one', '0000:27:00.0'), ('GPU-two', '00000000:27:00.0')])
        by_pci = pci_uuid_map([('GPU-one', '0000:27:00.0'), ('GPU-two', '0000:ad:00.0')])
        with patch('egl_devices.drm_pci', side_effect=['00000000:27:00.0', '00000000:ad:00.0']):
            with self.assertRaises(RuntimeError):
                drm_identity(['/dev/dri/card8', '/dev/dri/renderD128'], by_pci)


if __name__ == '__main__':
    unittest.main(verbosity=2)
