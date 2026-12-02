module core

import vtl

fn test_polyadd() ! {
    out := vtl.polyadd([1.0, 2.0], [3.0, 4.0])!
    assert out == [4.0, 6.0]
}

fn test_polysub() ! {
    out := vtl.polysub([5.0, 3.0], [2.0, 1.0])!
    assert out == [3.0, 2.0]
}

fn test_polymul() ! {
    // (x+1)(x+2) = x^2+3x+2 => descending [1,3,2]
    out := vtl.polymul([1.0, 1.0], [1.0, 2.0])!
    assert out == [1.0, 3.0, 2.0]
}
