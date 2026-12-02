module core

import vtl
import math
fn test_roots_basic() ! {
    out := vtl.roots([1.0, -3.0, 2.0])!
    assert out.len == 2
    // roots of (x-1)(x-2): 1,2
    mut sorted := out.clone()
    sorted.sort()
    assert math.abs(sorted[0] - 1.0) < 1e-9
    assert math.abs(sorted[1] - 2.0) < 1e-9
}
