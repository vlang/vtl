module core

import vtl
import math.complex as vcomplex

fn test_complex_is_real() ! {
    t := vtl.from_array[vcomplex.Complex]([
        vcomplex.Complex{ re: 1.0 },
        vcomplex.Complex{ re: 2.0, im: 3.0 },
    ], [2])!
    out := vtl.complex_is_real(t)!
    assert out.to_array() == [true, false]
}

fn test_complex_is_complex() ! {
    t := vtl.from_array[vcomplex.Complex]([
        vcomplex.Complex{ re: 1.0 },
        vcomplex.Complex{ re: 2.0, im: 3.0 },
    ], [2])!
    out := vtl.complex_is_complex(t)!
    assert out.to_array() == [false, true]
}
