"""验证上游步数识别更新后，原有 OS 地图恢复行为仍然可用。"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from module.exception import MapDetectionError
from module.map.camera import Camera
from module.os.camera import OSCamera


@pytest.mark.parametrize('message,recover', [
    ('Failed to find a free tile', True),
    ('Unexpected map error', False),
])
def test_update_view_only_recovers_known_detection_failure(monkeypatch, message, recover):
    """只恢复原有的找不到空格错误，其余识别错误继续向上传播。"""
    camera = object.__new__(OSCamera)
    camera._load_view_at_center = Mock()
    monkeypatch.setattr(Camera, '_update_view', Mock(side_effect=MapDetectionError(message)))

    if recover:
        assert camera._update_view() is True
        camera._load_view_at_center.assert_called_once_with()
    else:
        with pytest.raises(MapDetectionError, match=message):
            camera._update_view()
        camera._load_view_at_center.assert_not_called()


def test_center_recovery_restores_detector_after_failure():
    """恢复视图失败时也还原检测器，防止影响后续截图识别。"""
    camera = object.__new__(OSCamera)
    original_load = Mock()
    backend = SimpleNamespace(load=original_load)
    camera.device = SimpleNamespace(image=object())
    camera.view = SimpleNamespace(backend=backend, load=Mock(side_effect=RuntimeError('load failed')))

    with pytest.raises(RuntimeError, match='load failed'):
        camera._load_view_at_center()

    assert backend.load is original_load
