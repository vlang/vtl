module core

import vtl

fn test_binary_repr_basic() ! {
	out := vtl.binary_repr(3, none)!
	assert out == '11'
}

fn test_binary_repr_zero() ! {
	out := vtl.binary_repr(0, none)!
	assert out == '0'
}

fn test_binary_repr_width() ! {
	out := vtl.binary_repr(3, 4)!
	assert out == '0011'
}

fn test_binary_repr_negative() ! {
	out := vtl.binary_repr(-3, 4)!
	assert out == '1101'
}

fn test_binary_repr_zero_width() ! {
	// explicit zero width with nonzero num is an error
	if out := vtl.binary_repr(3, 0) {
		assert false
	} else {
		assert true
	}
	// (0, 0) special case returns '0'
	out := vtl.binary_repr(0, 0)!
	assert out == '0'
}

fn test_binary_repr_insufficient_width() ! {
	if out := vtl.binary_repr(19, 4) {
		assert false
	} else {
		assert true
	}
	if out := vtl.binary_repr(-9, 4) {
		assert false
	} else {
		assert true
	}
}
