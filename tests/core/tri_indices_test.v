module core

import vtl

fn test_tril_indices() ! {
    rows, cols := vtl.tril_indices(2, none)!
    assert rows.to_array() == [0, 1, 1]
    assert cols.to_array() == [0, 0, 1]
}

fn test_triu_indices() ! {
    rows, cols := vtl.triu_indices(2, none)!
    assert rows.to_array() == [0, 0, 1]
    assert cols.to_array() == [0, 1, 1]
}

fn test_tril_indices_offset() ! {
    rows, cols := vtl.tril_indices(2, -1)!
    assert rows.to_array() == [1]
    assert cols.to_array() == [0]
}
