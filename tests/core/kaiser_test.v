module core

import vtl

fn test_kaiser() ! {
    out := vtl.kaiser(4, 14.0)!
    assert out.shape == [4]
    assert out.get_nth(0) < 1e-3
    assert out.get_nth(3) < 1e-3
    assert out.get_nth(1) > 0.4
}

fn test_kaiser_single() ! {
    out := vtl.kaiser(1, 14.0)!
    assert out.to_array() == [1.0]
}
