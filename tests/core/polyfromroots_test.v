module core

import vtl

fn test_polyfromroots_basic() ! {
    out := vtl.polyfromroots([1.0, 2.0])!
    assert out == [1.0, -3.0, 2.0]
}

fn test_polyfromroots_empty() ! {
    out := vtl.polyfromroots([]f64{})!
    assert out == [1.0]
}

fn test_polyfromroots_single() ! {
    out := vtl.polyfromroots([5.0])!
    assert out == [1.0, -5.0]
}
