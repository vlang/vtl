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

fn test_binary_repr_positive_at_sign_boundary() ! {
	out := vtl.binary_repr(1, 63)!
	assert out.len == 63
	assert out == '000000000000000000000000000000000000000000000000000000000000001'
}

fn test_binary_repr_negative_wide() ! {
	assert vtl.binary_repr(-3, 32)! == '11111111111111111111111111111101'
	assert vtl.binary_repr(-3, 64)! == '1111111111111111111111111111111111111111111111111111111111111101'
	assert vtl.binary_repr(-9223372036854775807 - 1, 64)! == '1000000000000000000000000000000000000000000000000000000000000000'
	// Widths beyond 64 bits must sign-extend negative values.
	assert vtl.binary_repr(-3, 65)! == '1'.repeat(63) + '01'
	assert vtl.binary_repr(-1, 65)! == '1'.repeat(65)
}
