from types import SimpleNamespace
from unittest.mock import Mock

import module.os.map_operation as map_operation


def test_map_exit_finishes_when_already_on_normal_map(monkeypatch):
    timer = SimpleNamespace(reset=Mock(), reached=Mock(return_value=True))
    monkeypatch.setattr(map_operation, 'Timer', lambda *args, **kwargs: timer)
    main = object.__new__(map_operation.OSMapOperation)
    main.loop = lambda: iter((None,))
    main.is_in_map = Mock(return_value=True)
    main.is_in_special_zone = Mock(return_value=False)
    main.appear = Mock(return_value=False)
    main.appear_then_click = Mock(return_value=False)
    main.handle_popup_confirm = Mock(return_value=False)
    main.handle_map_event = Mock(return_value=False)
    main.zone_init = Mock()

    main.map_exit()

    main.zone_init.assert_called_once_with()
    main.appear_then_click.assert_not_called()
