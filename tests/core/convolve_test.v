module core

import vtl

fn test_convolve_full() ! {
    a := vtl.from_1d([1.0, 2.0, 3.0])!
    v := vtl.from_1d([0.0, 1.0, 0.5])!
    out := vtl.convolve(a, v, 'full')!
    // expected np.convolve([1,2,3],[0,1,0.5]) = [0,1,2.5,4,1.5]
    assert out.to_array() == [0.0, 1.0, 2.5, 4.0, 1.5]
}

fn test_convolve_valid() ! {
    a := vtl.from_1d([1.0, 2.0, 3.0, 4.0])!
    v := vtl.from_1d([1.0, 0.5])!
    out := vtl.convolve(a, v, 'valid')!
    assert out.to_array() == [2.5, 4.0, 5.5]
}

fn test_convolve_same() ! {
    a := vtl.from_1d([1.0, 2.0, 3.0])!
    v := vtl.from_1d([0.0, 1.0, 0.5])!
    out := vtl.convolve(a, v, 'same')!
    assert out.to_array() == [1.0, 2.5, 4.0]
}
