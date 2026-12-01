module core

import vtl

fn test_histogram_basic() ! {
    a := vtl.from_1d([0.0, 0.5, 1.0, 1.5, 2.0])!
    counts, edges := vtl.histogram(a, 2, [0.0, 2.0])!
    assert counts.to_array() == [2, 3]
    assert edges.to_array() == [0.0, 1.0, 2.0]
}

fn test_histogram_custom_range() ! {
    a := vtl.from_1d([0.0, 1.0, 2.0])!
    counts, _ := vtl.histogram(a, 2, [0.0, 1.0])!
    assert counts.to_array() == [1, 1]
}

fn test_histogram_invalid_bins() ! {
    a := vtl.from_1d([1.0])!
    if _, _ := vtl.histogram(a, 0, none) {
        assert false, 'expected error'
    }
}
