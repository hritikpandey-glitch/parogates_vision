import pytest

from vision.counting import Line, LineCrossing


def walk(lc, tid, points):
    return [lc.update(tid, x, y) for x, y in points]


def xs(a, b, n=20, y=0.5):
    return [(a + (b - a) * i / (n - 1), y) for i in range(n)]


def test_vertical_line_left_to_right_is_positive():
    lc = LineCrossing(Line(0.5, 0, 0.5, 1))
    assert sum(1 for r in walk(lc, 1, xs(0.1, 0.9)) if r == 1) == 1


def test_vertical_line_right_to_left_is_negative():
    lc = LineCrossing(Line(0.5, 0, 0.5, 1))
    res = walk(lc, 1, xs(0.9, 0.1))
    assert res.count(-1) == 1 and res.count(1) == 0


def test_endpoint_order_does_not_change_direction():
    lc = LineCrossing(Line(0.5, 1, 0.5, 0))  # drawn bottom-to-top
    assert walk(lc, 1, xs(0.1, 0.9)).count(1) == 1


def test_horizontal_line_top_to_bottom_is_positive():
    lc = LineCrossing(Line(0, 0.5, 1, 0.5))
    pts = [(0.5, 0.1 + 0.8 * i / 19) for i in range(20)]
    assert walk(lc, 1, pts).count(1) == 1


@pytest.mark.parametrize("direction,expected", [("any", 2), ("positive", 1), ("negative", 1)])
def test_direction_filter(direction, expected):
    lc = LineCrossing(Line(0.5, 0, 0.5, 1), direction)
    n = sum(1 for r in walk(lc, 1, xs(0.1, 0.9)) if r) + sum(1 for r in walk(lc, 2, xs(0.9, 0.1)) if r)
    assert n == expected


def test_jitter_on_line_counts_once():
    lc = LineCrossing(Line(0.5, 0, 0.5, 1))
    pts = xs(0.2, 0.5, 10) + [(0.5 + d, 0.5) for d in (0.004, -0.006, 0.008, -0.003, 0.02, -0.02, 0.03, -0.03)] \
        + xs(0.5, 0.9, 10)
    assert sum(1 for r in walk(lc, 7, pts) if r) == 1


def test_back_and_forth_counts_once_per_track():
    lc = LineCrossing(Line(0.5, 0, 0.5, 1))
    pts = xs(0.2, 0.8) + xs(0.8, 0.2) + xs(0.2, 0.8)
    assert sum(1 for r in walk(lc, 3, pts) if r) == 1


def test_track_starting_on_far_side_is_not_counted():
    lc = LineCrossing(Line(0.5, 0, 0.5, 1))
    assert not any(walk(lc, 1, xs(0.6, 0.9)))


def test_passing_beside_a_short_segment_is_not_counted():
    lc = LineCrossing(Line(0.5, 0.0, 0.5, 0.3))
    assert not any(walk(lc, 1, xs(0.1, 0.9, y=0.8)))


def test_independent_tracks():
    lc = LineCrossing(Line(0.5, 0, 0.5, 1))
    a, b = xs(0.1, 0.9), xs(0.1, 0.9, y=0.3)
    total = 0
    for pa, pb in zip(a, b):
        total += bool(lc.update(1, *pa)) + bool(lc.update(2, *pb))
    assert total == 2


def test_zero_length_line_rejected():
    with pytest.raises(ValueError):
        Line(0.3, 0.3, 0.3, 0.3)
