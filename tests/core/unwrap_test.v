module core

import vtl
import math

fn test_unwrap_basic() ! {
    // phase with a 2pi jump
    p := vtl.from_1d([0.0, 1.5, 3.0, 5.0])!
    // Actually construct a wrapped signal
    vals := vtl.from_1d([0.0, 1.0, 2.0, -2.0, -1.0, 0.0])!
    out := vtl.unwrap(vals, none, none, none)!
    println(out.to_array())
}

fn test_unwrap_no_change() ! {
    p := vtl.from_1d([0.0, 0.5, 1.0])!
    out := vtl.unwrap(p, none, none, none)!
    for i in 0 .. p.size() {
        assert math.abs(out.get_nth(i) - p.get_nth(i)) < 1e-9
    }
}
