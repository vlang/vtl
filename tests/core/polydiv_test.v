module core

import vtl

fn test_polydiv_basic() ! {
    // (x^2+3x+2)/(x+1) = x+2 remainder 0
    q, r := vtl.polydiv([1.0, 3.0, 2.0], [1.0, 1.0])!
    assert q == [1.0, 2.0]
    assert r == [0.0]
}

fn test_polydiv_remainder() ! {
    // (x^2+1)/(x+1) = x-1 remainder 2
    q, r := vtl.polydiv([1.0, 0.0, 1.0], [1.0, 1.0])!
    assert q == [1.0, -1.0]
    assert r == [2.0]
}

fn test_polydiv_zero_divisor() ! {
    if _, _ := vtl.polydiv([1.0], [0.0]) {
        assert false, 'expected error'
    }
}
