from app.services import search_service


class FakeLocator:
    def __init__(self, visible_fn, count_fn=None):
        self._visible_fn = visible_fn
        self._count_fn = count_fn or (lambda: 1)

    @property
    def first(self):
        return self

    def nth(self, _index):
        return self

    async def count(self):
        return self._count_fn()

    async def is_visible(self):
        return self._visible_fn()

    async def scroll_into_view_if_needed(self):
        pass

    async def focus(self):
        pass


class FakePage:
    def __init__(self, states):
        self.states = states
        self.step = 0

    def _state(self):
        return self.states[min(self.step, len(self.states) - 1)]

    def locator(self, selector):
        if "ngx-spinner" in selector or "spinner-border" in selector:
            return FakeLocator(lambda: self._state()["loading"],
                               count_fn=lambda: 1 if self._state()["loading"] else 0)
        if "typedCatcha" in selector:
            return FakeLocator(lambda: True)
        return FakeLocator(lambda: self._state()["results"])

    def get_by_text(self, _text):
        return FakeLocator(lambda: self._state()["empty"])

    async def wait_for_timeout(self, _ms):
        self.step += 1


async def test_wait_for_results_ignores_empty_text_while_spinner_visible():
    page = FakePage([
        {"loading": True, "results": False, "empty": True},
        {"loading": True, "results": False, "empty": True},
        {"loading": False, "results": True, "empty": False},
    ])
    assert await search_service.wait_for_results(page) is True
    assert page.step == 2


async def test_wait_for_results_ignores_brief_stale_empty_before_spinner():
    page = FakePage([
        {"loading": False, "results": False, "empty": True},
        {"loading": True, "results": False, "empty": True},
        {"loading": False, "results": True, "empty": False},
    ])
    assert await search_service.wait_for_results(page) is True
    assert page.step == 2


async def test_wait_for_results_returns_false_after_sustained_empty():
    page = FakePage([
        {"loading": False, "results": False, "empty": True},
    ])
    assert await search_service.wait_for_results(page) is False
    assert page.step == 2


async def test_wait_for_results_returns_true_even_if_loader_stays_visible():
    page = FakePage([
        {"loading": True, "results": True, "empty": False},
    ])
    assert await search_service.wait_for_results(page) is True
    assert page.step == 0
