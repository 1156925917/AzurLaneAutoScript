from types import SimpleNamespace
from unittest.mock import Mock

from module.os_shop.assets import PORT_SUPPLY_CHECK
from module.os_shop.shop import OSShop


def test_os_shop_stops_clicking_item_when_purchase_dialog_never_opens():
    shop = object.__new__(OSShop)
    shop.device = SimpleNamespace(screenshot=Mock(), click=Mock())
    shop.interval_clear = Mock()
    shop.handle_map_get_items = Mock(return_value=False)
    shop.appear_then_click = Mock(return_value=False)
    shop.appear = Mock(side_effect=lambda button, **kwargs: button == PORT_SUPPLY_CHECK)
    shop.handle_popup_confirm = Mock(return_value=False)
    button = SimpleNamespace(name='test item')

    assert shop.os_shop_buy_execute(button) is False
    assert shop.device.click.call_count == 3
