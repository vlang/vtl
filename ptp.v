module vtl

// ptp returns the peak-to-peak (max minus min) value of `t`, matching NumPy's
// `numpy.ptp`. An empty input returns zero.
pub fn ptp(t &Tensor[f64]) !f64 {
	if t.size == 0 {
		return 0.0
	}
	mut low := t.get_nth(0)
	mut high := low
	for i in 1 .. t.size {
		value := t.get_nth(i)
		if value < low {
			low = value
		}
		if value > high {
			high = value
		}
	}
	return high - low
}
