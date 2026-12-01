module core

import vtl

fn test_gradient_basic() ! {
    f := vtl.from_1d([1.0, 4.0, 9.0, 16.0])!
    out := vtl.gradient(f, none)!
    assert out.to_array() == [3.0, 4.0, 6.0, 7.0]
}

fn test_gradient_spacing() ! {
    f := vtl.from_1d([0.0, 2.0, 4.0])!
    out := vtl.gradient(f, 2.0)!
    assert out.to_array() == [1.0, 1.0, 1.0]
}

fn test_gradient_single() ! {
    f := vtl.from_1d([5.0])!
    out := vtl.gradient(f, none)!
    assert out.to_array() == [0.0]
}
