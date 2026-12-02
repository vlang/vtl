module core

import vtl

fn test_geomspace_basic() ! {
    out := vtl.geomspace[f64](1.0, 8.0, 4, none)!
    assert out.to_array() == [1.0, 2.0, 4.0, 8.0]
}

fn test_geomspace_no_endpoint() ! {
    out := vtl.geomspace[f64](1.0, 8.0, 3, false)!
    assert out.to_array() == [1.0, 2.0, 4.0]
}

fn test_geomspace_negative() ! {
    out := vtl.geomspace[f64](-1.0, -8.0, 4, none)!
    assert out.to_array() == [-1.0, -2.0, -4.0, -8.0]
}
