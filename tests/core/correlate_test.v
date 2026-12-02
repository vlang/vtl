module core

import vtl

fn test_correlate_full() ! {
	a := vtl.from_1d([1.0, 2.0, 3.0])!
	v := vtl.from_1d([0.0, 1.0, 0.5])!
	out := vtl.correlate(a, v, 'full')!
	assert out.to_array() == [0.5, 2.0, 3.5, 3.0, 0.0]
}

fn test_correlate_valid() ! {
	a := vtl.from_1d([1.0, 2.0, 3.0])!
	v := vtl.from_1d([0.0, 1.0, 0.5])!
	out := vtl.correlate(a, v, 'valid')!
	assert out.to_array() == [3.5]
}

fn test_correlate_rejects_matrix_operands() ! {
	matrix := vtl.from_2d([[1.0, 2.0], [3.0, 4.0]])!
	vector := vtl.from_1d([1.0, 2.0])!
	if _ := vtl.correlate(matrix, vector, 'full') {
		assert false, 'expected an error for a rank-two first operand'
	}
	if _ := vtl.correlate(vector, matrix, 'full') {
		assert false, 'expected an error for a rank-two second operand'
	}
}

fn test_correlate_rejects_empty_second_operand() ! {
	a := vtl.from_1d([1.0])!
	empty := vtl.from_1d[f64]([])!
	if _ := vtl.correlate(a, empty, 'valid') {
		assert false, 'expected an error for an empty second operand'
	}
}

fn test_correlate_rejects_empty_first_operand() ! {
	empty := vtl.from_1d[f64]([])!
	v := vtl.from_1d([1.0, 2.0])!
	if _ := vtl.correlate(empty, v, 'full') {
		assert false, 'expected an error for an empty first operand'
	}
}

fn test_correlate_rejects_two_empty_operands() ! {
	empty := vtl.from_1d[f64]([])!
	if _ := vtl.correlate(empty, empty, 'full') {
		assert false, 'expected an error for two empty operands'
	}
}

fn test_correlate_valid_large_input_computes_only_overlap() ! {
	a := vtl.ones[f64]([100000])
	v := vtl.ones[f64]([100000])
	out := vtl.correlate(a, v, 'valid')!
	assert out.to_array() == [100000.0]
}

fn test_correlate_valid_with_longer_second_input() ! {
	a := vtl.from_1d([1.0, 2.0])!
	v := vtl.from_1d([3.0, 4.0, 5.0])!
	out := vtl.correlate(a, v, 'valid')!
	assert out.to_array() == [14.0, 11.0]
}

fn test_correlate_full_with_longer_second_input() ! {
	a := vtl.from_1d([1.0, 2.0])!
	v := vtl.from_1d([3.0, 4.0, 5.0])!
	out := vtl.correlate(a, v, 'full')!
	assert out.to_array() == [5.0, 14.0, 11.0, 6.0]
}

fn test_correlate_same_with_longer_second_input() ! {
	a := vtl.from_1d([1.0])!
	v := vtl.from_1d([1.0, 2.0, 3.0])!
	out := vtl.correlate(a, v, 'same')!
	assert out.to_array() == [3.0, 2.0, 1.0]
}

fn test_correlate_same_even_length_with_longer_second_input() ! {
	a := vtl.from_1d([1.0, 2.0])!
	v := vtl.from_1d([1.0, 2.0, 3.0, 4.0])!
	out := vtl.correlate(a, v, 'same')!
	assert out.to_array() == [11.0, 8.0, 5.0, 2.0]
}

fn test_correlate_same_with_longer_first_input() ! {
	a := vtl.from_1d([1.0, 2.0, 3.0])!
	v := vtl.from_1d([1.0, 2.0])!
	out := vtl.correlate(a, v, 'same')!
	assert out.to_array() == [2.0, 5.0, 8.0]
}

fn test_correlate_rejects_unknown_mode() ! {
	a := vtl.from_1d([1.0, 2.0])!
	v := vtl.from_1d([3.0, 4.0])!
	if _ := vtl.correlate(a, v, 'bogus') {
		assert false, 'expected an error for an unsupported mode'
	}
}
