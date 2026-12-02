module core

import vtl
import math

fn test_hamming() ! {
    out := vtl.hamming(4)!
    assert out.shape == [4]
    assert math.abs(out.get_nth(0) - 0.08) < 1e-12
    assert math.abs(out.get_nth(3) - 0.08) < 1e-12
}

fn test_blackman_single() ! {
    out := vtl.blackman(1)!
    assert out.to_array() == [1.0]
}
