module vtl

// vdot returns the dot product of two flattened tensors, conjugating the
// first argument for complex inputs. For real f64 tensors this matches
// NumPy's `numpy.vdot`.
pub fn vdot(a &Tensor[f64], b &Tensor[f64]) !f64 {
	if a.size != b.size {
		return error('vdot: inputs must have the same number of elements')
	}
	mut result := 0.0
	for i in 0 .. a.size {
		result += a.get_nth(i) * b.get_nth(i)
	}
	return result
}
