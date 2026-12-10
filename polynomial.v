module vtl

import math

// Polynomial stores power-series coefficients in ascending order:
// coefficients[i] is the coefficient of x^i.
pub struct Polynomial {
pub:
	coefficients []f64
}

// polynomial constructs a power-series Polynomial from ascending coefficients, trimming trailing zeros.
pub fn polynomial(coefficients []f64) !Polynomial {
	if coefficients.len == 0 {
		return error('polynomial requires at least one coefficient')
	}
	mut result := Polynomial{ coefficients: coefficients.clone() }
	result.trim()
	return result
}

fn (mut p Polynomial) trim() {
	for p.coefficients.len > 1 && p.coefficients[p.coefficients.len - 1] == 0.0 {
		p.coefficients.delete_last()
	}
}

// degree returns the degree of the polynomial.
pub fn (p Polynomial) degree() int {
	return p.coefficients.len - 1
}

// eval evaluates the polynomial at scalar x using Horner's method.
pub fn (p Polynomial) eval(x f64) f64 {
	mut result := 0.0
	for i := p.coefficients.len - 1; i >= 0; i-- {
		result = result * x + p.coefficients[i]
	}
	return result
}

// eval_tensor evaluates the polynomial elementwise across input.
pub fn (p Polynomial) eval_tensor(input &Tensor[f64]) !&Tensor[f64] {
	return input.nmap([input], fn [p] (values []f64, _ []int) f64 {
		return p.eval(values[0])
	})
}

// add returns the sum of two polynomials.
pub fn (p Polynomial) add(other Polynomial) Polynomial {
	size := if p.coefficients.len > other.coefficients.len {
		p.coefficients.len
	} else {
		other.coefficients.len
	}
	mut coefficients := []f64{len: size}
	for i in 0 .. size {
		if i < p.coefficients.len {
			coefficients[i] += p.coefficients[i]
		}
		if i < other.coefficients.len {
			coefficients[i] += other.coefficients[i]
		}
	}
	mut result := Polynomial{ coefficients: coefficients }
	result.trim()
	return result
}

// mul returns the product of two polynomials.
pub fn (p Polynomial) mul(other Polynomial) Polynomial {
	mut coefficients := []f64{len: p.coefficients.len + other.coefficients.len - 1}
	for i, a in p.coefficients {
		for j, b in other.coefficients {
			coefficients[i + j] += a * b
		}
	}
	return Polynomial{ coefficients: coefficients }
}

// derivative returns the first derivative of the polynomial.
pub fn (p Polynomial) derivative() Polynomial {
	if p.coefficients.len == 1 {
		return Polynomial{ coefficients: [0.0] }
	}
	mut coefficients := []f64{len: p.coefficients.len - 1}
	for i in 1 .. p.coefficients.len {
		coefficients[i - 1] = f64(i) * p.coefficients[i]
	}
	return Polynomial{ coefficients: coefficients }
}

// integral returns the antiderivative of the polynomial with the given integration constant.
pub fn (p Polynomial) integral(constant f64) Polynomial {
	mut coefficients := []f64{len: p.coefficients.len + 1}
	coefficients[0] = constant
	for i, coefficient in p.coefficients {
		coefficients[i + 1] = coefficient / f64(i + 1)
	}
	return Polynomial{ coefficients: coefficients }
}

struct PolynomialRootEvaluation {
	value        f64
	absolute_sum f64
}

fn polynomial_root_evaluation(p Polynomial, x f64) !PolynomialRootEvaluation {
	mut value := p.coefficients[p.coefficients.len - 1]
	mut absolute_sum := math.abs(value)
	for index := p.coefficients.len - 2; index >= 0; index-- {
		value = value * x + p.coefficients[index]
		absolute_sum = absolute_sum * math.abs(x) + math.abs(p.coefficients[index])
		if !math.is_finite(value) || !math.is_finite(absolute_sum) {
			return error('polynomial root evaluation overflowed')
		}
	}
	return PolynomialRootEvaluation{
		value:        value
		absolute_sum: absolute_sum
	}
}

fn polynomial_root_is_zero(evaluation PolynomialRootEvaluation, degree int) bool {
	tolerance := evaluation.absolute_sum * f64(degree + 1) * 1.7763568394002505e-15
	return math.is_finite(tolerance) && math.abs(evaluation.value) <= tolerance
}

fn polynomial_roots_match(a f64, b f64) bool {
	scale := math.max(math.abs(a), math.abs(b))
	return a == b || (scale > 0.0 && math.abs(a - b) <= scale * 8.881784197001252e-16)
}

fn bisect_polynomial_root(p Polynomial, left f64, right f64, left_value f64) !f64 {
	mut low := left
	mut high := right
	mut low_value := left_value
	for _ in 0 .. 128 {
		midpoint := low * 0.5 + high * 0.5
		if midpoint == low || midpoint == high {
			break
		}
		midpoint_value := polynomial_root_evaluation(p, midpoint)!.value
		if midpoint_value == 0.0 {
			return midpoint
		}
		if (low_value < 0.0) != (midpoint_value < 0.0) {
			high = midpoint
		} else {
			low = midpoint
			low_value = midpoint_value
		}
	}
	return low * 0.5 + high * 0.5
}

// roots returns finite real roots in ascending order, including multiplicity.
// Complex roots are omitted; non-finite inputs, overflowing evaluations, and
// numerically ambiguous multiplicities return errors.
pub fn (p Polynomial) roots() ![]f64 {
	if p.coefficients.len == 0 {
		return error('polynomial roots require at least one coefficient')
	}
	mut normalized := Polynomial{ coefficients: p.coefficients.clone() }
	normalized.trim()
	if normalized.coefficients.len != p.coefficients.len {
		return normalized.roots()
	}
	for coefficient in p.coefficients {
		if !math.is_finite(coefficient) {
			return error('polynomial roots require finite coefficients')
		}
	}
	match p.degree() {
		0 { return error('constant polynomial has no finite roots') }
		1 {
			root := -p.coefficients[0] / p.coefficients[1]
			if !math.is_finite(root) {
				return error('polynomial root overflowed')
			}
			return [root]
		}
		2 {
			a, b, c := p.coefficients[2], p.coefficients[1], p.coefficients[0]
			scale := math.max(math.abs(a), math.max(math.abs(b), math.abs(c)))
			scaled_a, scaled_b, scaled_c := a / scale, b / scale, c / scale
			discriminant := scaled_b * scaled_b - 4.0 * scaled_a * scaled_c
			discriminant_scale := scaled_b * scaled_b + 4.0 * math.abs(scaled_a * scaled_c)
			discriminant_tolerance := discriminant_scale * 1.7763568394002505e-15
			if !math.is_finite(discriminant) {
				return error('quadratic root discriminant overflowed')
			}
			if discriminant != 0.0 && math.abs(discriminant) <= discriminant_tolerance {
				return error('quadratic root multiplicity is numerically indeterminate')
			}
			if discriminant < 0.0 {
				return []f64{}
			}
			if discriminant == 0.0 {
				root := -scaled_b / (2.0 * scaled_a)
				if !math.is_finite(root) {
					return error('quadratic root overflowed')
				}
				return [root, root]
			}
			root := math.sqrt(discriminant)
			// Use the product of roots for the second root to avoid cancellation.
			if b >= 0 {
				q := -0.5 * (scaled_b + root)
				mut roots := [q / scaled_a, scaled_c / q]
				if !math.is_finite(roots[0]) || !math.is_finite(roots[1]) {
					return error('quadratic root overflowed')
				}
				roots.sort()
				return roots
			}
			q := -0.5 * (scaled_b - root)
			mut roots := [scaled_c / q, q / scaled_a]
			if !math.is_finite(roots[0]) || !math.is_finite(roots[1]) {
				return error('quadratic root overflowed')
			}
			roots.sort()
			return roots
		}
		else {
			leading := math.abs(p.coefficients[p.coefficients.len - 1])
			if leading == 0.0 || !math.is_finite(leading) {
				return error('polynomial roots require a finite non-zero leading coefficient')
			}
			mut max_ratio := 0.0
			for coefficient in p.coefficients[..p.coefficients.len - 1] {
				ratio := math.abs(coefficient / leading)
				if !math.is_finite(ratio) {
					return error('polynomial root bound overflowed')
				}
				max_ratio = math.max(max_ratio, ratio)
			}
			bound := max_ratio + 1.0
			if !math.is_finite(bound) {
				return error('polynomial root bound overflowed')
			}
			critical_roots := p.derivative().roots()!
			mut critical_points := []f64{cap: critical_roots.len}
			for root in critical_roots {
				if math.abs(root) > bound {
					return error('polynomial derivative root exceeded the root bound')
				}
				mut duplicate := false
				for point in critical_points {
					if polynomial_roots_match(root, point) {
						duplicate = true
						break
					}
				}
				if !duplicate {
					critical_points << root
				}
			}
			critical_points.sort()
			mut points := []f64{cap: critical_points.len + 2}
			mut values := []f64{cap: critical_points.len + 2}
			mut points_are_roots := []bool{cap: critical_points.len + 2}
			points << -bound
			values << polynomial_root_evaluation(p, -bound)!.value
			points_are_roots << false
			mut roots := []f64{}
			for point in critical_points {
				evaluation := polynomial_root_evaluation(p, point)!
				is_root := evaluation.value == 0.0
				if !is_root && polynomial_root_is_zero(evaluation, p.degree()) {
					return error('polynomial root multiplicity is numerically indeterminate')
				}
				points << point
				values << evaluation.value
				points_are_roots << is_root
				if is_root {
					mut multiplicity := 1
					for derivative_root in critical_roots {
						if polynomial_roots_match(point, derivative_root) {
							multiplicity++
						}
					}
					for _ in 0 .. multiplicity {
						roots << point
					}
				}
			}
			points << bound
			values << polynomial_root_evaluation(p, bound)!.value
			points_are_roots << false
			for index in 0 .. points.len - 1 {
				if points_are_roots[index] || points_are_roots[index + 1] {
					continue
				}
				left_value := values[index]
				right_value := values[index + 1]
				if (left_value < 0.0) != (right_value < 0.0) {
					roots << bisect_polynomial_root(p, points[index], points[index + 1],
						left_value)!
				}
			}
			roots.sort()
			return roots
		}
	}
}

// Chebyshev stores coefficients in ascending first-kind basis order:
// coefficients[i] multiplies T_i after mapping domain to window.
pub struct Chebyshev {
pub:
	coefficients []f64
	domain       [2]f64
	window       [2]f64
}

// chebyshev constructs a first-kind Chebyshev series from ascending coefficients and domain/window bounds.
pub fn chebyshev(coefficients []f64, domain [2]f64, window [2]f64) !Chebyshev {
	validate_polynomial_mapping(domain, window, 'chebyshev')!
	if coefficients.len == 0 {
		return error('chebyshev requires at least one coefficient')
	}
	mut trimmed := coefficients.clone()
	for trimmed.len > 1 && trimmed[trimmed.len - 1] == 0 {
		trimmed.delete_last()
	}
	return Chebyshev{
		coefficients: trimmed
		domain:       domain
		window:       window
	}
}

// degree returns the degree of the Chebyshev series.
pub fn (p Chebyshev) degree() int {
	return p.coefficients.len - 1
}

// eval evaluates the Chebyshev series at scalar x using Clenshaw's recurrence.
pub fn (p Chebyshev) eval(x f64) f64 {
	mapped_x := p.window[0] + (x - p.domain[0]) * (p.window[1] - p.window[0]) /
		(p.domain[1] - p.domain[0])
	mut next := 0.0
	mut next_next := 0.0
	for index := p.coefficients.len - 1; index >= 1; index-- {
		current := 2.0 * mapped_x * next - next_next + p.coefficients[index]
		next_next = next
		next = current
	}
	return mapped_x * next - next_next + p.coefficients[0]
}

// eval_tensor evaluates the Chebyshev series elementwise across input.
pub fn (p Chebyshev) eval_tensor(input &Tensor[f64]) !&Tensor[f64] {
	return input.nmap([input], fn [p] (values []f64, _ []int) f64 {
		return p.eval(values[0])
	})
}

// to_polynomial converts the Chebyshev series to an equivalent power-series Polynomial.
pub fn (p Chebyshev) to_polynomial() !Polynomial {
	validate_polynomial_mapping(p.domain, p.window, 'chebyshev')!
	if p.coefficients.len == 0 {
		return error('chebyshev requires at least one coefficient')
	}
	offset := p.window[0] - p.domain[0] * (p.window[1] - p.window[0]) /
		(p.domain[1] - p.domain[0])
	scale := (p.window[1] - p.window[0]) / (p.domain[1] - p.domain[0])
	if math.is_nan(offset) || math.is_inf(offset, 0) || math.is_nan(scale) || math.is_inf(scale, 0) {
		return error('chebyshev: domain mapping overflowed during power-basis conversion')
	}
	mut previous := Polynomial{ coefficients: [1.0] }
	mut result := scale_polynomial(previous, p.coefficients[0])
	if p.coefficients.len == 1 {
		for coefficient in result.coefficients {
			if math.is_nan(coefficient) || math.is_inf(coefficient, 0) {
				return error('chebyshev: coefficients overflowed during power-basis conversion')
			}
		}
		return polynomial(result.coefficients)
	}
	mut current := Polynomial{ coefficients: [offset, scale] }
	result = result.add(scale_polynomial(current, p.coefficients[1]))
	for index in 2 .. p.coefficients.len {
		next := polynomial_multiply_affine(current, 2.0 * scale, 2.0 * offset).add(scale_polynomial(previous,
			-1.0))
		result = result.add(scale_polynomial(next, p.coefficients[index]))
		previous = current
		current = next
	}
	for coefficient in result.coefficients {
		if math.is_nan(coefficient) || math.is_inf(coefficient, 0) {
			return error('chebyshev: coefficients overflowed during power-basis conversion')
		}
	}
	return polynomial(result.coefficients)
}

// derivative returns the first derivative of the Chebyshev series.
pub fn (p Chebyshev) derivative() !Chebyshev {
	ordinary := p.to_polynomial()!.derivative()
	return chebyshev_from_polynomial(ordinary, p.domain, p.window)
}

// integral returns the antiderivative of the Chebyshev series with the given integration constant.
pub fn (p Chebyshev) integral(constant f64) !Chebyshev {
	ordinary := p.to_polynomial()!.integral(constant)
	return chebyshev_from_polynomial(ordinary, p.domain, p.window)
}

// roots returns the finite real roots of the Chebyshev series in ascending order.
pub fn (p Chebyshev) roots() ![]f64 {
	return p.to_polynomial()!.roots()
}

// add returns the sum of two Chebyshev series with matching domain and window.
pub fn (p Chebyshev) add(other Chebyshev) !Chebyshev {
	if p.domain != other.domain || p.window != other.window {
		return error('chebyshev addition requires matching domain and window')
	}
	size := if p.coefficients.len > other.coefficients.len {
		p.coefficients.len
	} else {
		other.coefficients.len
	}
	mut coefficients := []f64{len: size}
	for index in 0 .. size {
		if index < p.coefficients.len {
			coefficients[index] += p.coefficients[index]
		}
		if index < other.coefficients.len {
			coefficients[index] += other.coefficients[index]
		}
	}
	return chebyshev(coefficients, p.domain, p.window)
}

// mul returns the product of two Chebyshev series with matching domain and window.
pub fn (p Chebyshev) mul(other Chebyshev) !Chebyshev {
	if p.domain != other.domain || p.window != other.window {
		return error('chebyshev multiplication requires matching domain and window')
	}
	left := p.to_polynomial()!
	right := other.to_polynomial()!
	return chebyshev_from_polynomial(left.mul(right), p.domain, p.window)
}

// chebyshev_from_polynomial converts a power-series Polynomial into the Chebyshev basis on domain and window.
pub fn chebyshev_from_polynomial(p Polynomial, domain [2]f64, window [2]f64) !Chebyshev {
	validate_polynomial_mapping(domain, window, 'chebyshev_from_polynomial')!
	if p.coefficients.len == 0 {
		return error('chebyshev_from_polynomial requires at least one coefficient')
	}
	scale := (domain[1] - domain[0]) / (window[1] - window[0])
	offset := domain[0] - window[0] * scale
	if math.is_nan(offset) || math.is_inf(offset, 0) || math.is_nan(scale) || math.is_inf(scale, 0) {
		return error('chebyshev_from_polynomial: domain mapping overflowed during conversion')
	}
	normalized_polynomial := polynomial(p.coefficients)!
	polynomial_in_window := polynomial_compose_affine(normalized_polynomial, scale, offset)
	degree := polynomial_in_window.degree()
	mut basis := []Polynomial{len: degree + 1}
	basis[0] = Polynomial{ coefficients: [1.0] }
	if degree > 0 {
		basis[1] = Polynomial{ coefficients: [0.0, 1.0] }
	}
	for index in 2 .. degree + 1 {
		basis[index] = polynomial_multiply_affine(basis[index - 1], 2.0, 0.0).add(scale_polynomial(basis[index - 2], -1.0))
	}
	mut residual := polynomial_in_window.coefficients.clone()
	mut coefficients := []f64{len: degree + 1}
	for index := degree; index >= 0; index-- {
		leading := basis[index].coefficients[index]
		coefficients[index] = residual[index] / leading
		for power in 0 .. index + 1 {
			residual[power] -= coefficients[index] * basis[index].coefficients[power]
		}
	}
	for coefficient in coefficients {
		if math.is_nan(coefficient) || math.is_inf(coefficient, 0) {
			return error('chebyshev_from_polynomial: coefficients overflowed during conversion')
		}
	}
	return chebyshev(coefficients, domain, window)
}

// chebyshev_fit computes a least-squares Chebyshev fit of the given degree over domain and window.
pub fn chebyshev_fit(x []f64, y []f64, degree int, domain [2]f64, window [2]f64) !Chebyshev {
	validate_polynomial_mapping(domain, window, 'chebyshev_fit')!
	mut mapped_x := []f64{len: x.len}
	for index, value in x {
		mapped_x[index] = window[0] + (value - domain[0]) * (window[1] - window[0]) /
			(domain[1] - domain[0])
	}
	fitted := polynomial_fit(mapped_x, y, degree)!
	in_window_basis := chebyshev_from_polynomial(fitted, window, window)!
	return chebyshev(in_window_basis.coefficients, domain, window)
}

// Legendre stores coefficients in ascending basis order:
// coefficients[i] multiplies P_i after mapping domain to window.
pub struct Legendre {
pub:
	coefficients []f64
	domain       [2]f64
	window       [2]f64
}

// legendre constructs a Legendre series from ascending coefficients and domain/window bounds.
pub fn legendre(coefficients []f64, domain [2]f64, window [2]f64) !Legendre {
	validate_polynomial_mapping(domain, window, 'legendre')!
	if coefficients.len == 0 {
		return error('legendre requires at least one coefficient')
	}
	mut trimmed := coefficients.clone()
	for trimmed.len > 1 && trimmed[trimmed.len - 1] == 0 {
		trimmed.delete_last()
	}
	return Legendre{
		coefficients: trimmed
		domain:       domain
		window:       window
	}
}

// degree returns the degree of the Legendre series.
pub fn (p Legendre) degree() int {
	return p.coefficients.len - 1
}

// eval evaluates the Legendre series at scalar x.
pub fn (p Legendre) eval(x f64) f64 {
	mapped_x := p.window[0] + (x - p.domain[0]) * (p.window[1] - p.window[0]) /
		(p.domain[1] - p.domain[0])
	if p.coefficients.len == 1 {
		return p.coefficients[0]
	}
	mut previous := 1.0
	mut current := mapped_x
	mut result := p.coefficients[0] + p.coefficients[1] * current
	for index in 2 .. p.coefficients.len {
		next := ((2.0 * f64(index) - 1.0) * mapped_x * current -
			(f64(index) - 1.0) * previous) / f64(index)
		result += p.coefficients[index] * next
		previous = current
		current = next
	}
	return result
}

// eval_tensor evaluates the Legendre series elementwise across input.
pub fn (p Legendre) eval_tensor(input &Tensor[f64]) !&Tensor[f64] {
	return input.nmap([input], fn [p] (values []f64, _ []int) f64 {
		return p.eval(values[0])
	})
}

// to_polynomial converts the Legendre series to an equivalent power-series Polynomial.
pub fn (p Legendre) to_polynomial() !Polynomial {
	validate_polynomial_mapping(p.domain, p.window, 'legendre')!
	if p.coefficients.len == 0 {
		return error('legendre requires at least one coefficient')
	}
	offset := p.window[0] - p.domain[0] * (p.window[1] - p.window[0]) /
		(p.domain[1] - p.domain[0])
	scale := (p.window[1] - p.window[0]) / (p.domain[1] - p.domain[0])
	if math.is_nan(offset) || math.is_inf(offset, 0) || math.is_nan(scale) || math.is_inf(scale, 0) {
		return error('legendre: domain mapping overflowed during power-basis conversion')
	}
	mut previous := Polynomial{ coefficients: [1.0] }
	mut result := scale_polynomial(previous, p.coefficients[0])
	if p.coefficients.len == 1 {
		if math.is_nan(result.coefficients[0]) || math.is_inf(result.coefficients[0], 0) {
			return error('legendre: coefficients overflowed during power-basis conversion')
		}
		return polynomial(result.coefficients)
	}
	mut current := Polynomial{ coefficients: [offset, scale] }
	result = result.add(scale_polynomial(current, p.coefficients[1]))
	for index in 2 .. p.coefficients.len {
		first_factor := (2.0 * f64(index) - 1.0) / f64(index)
		second_factor := (f64(index) - 1.0) / f64(index)
		next := polynomial_multiply_affine(current, first_factor * scale,
			first_factor * offset).add(scale_polynomial(previous, -second_factor))
		result = result.add(scale_polynomial(next, p.coefficients[index]))
		previous = current
		current = next
	}
	for coefficient in result.coefficients {
		if math.is_nan(coefficient) || math.is_inf(coefficient, 0) {
			return error('legendre: coefficients overflowed during power-basis conversion')
		}
	}
	return polynomial(result.coefficients)
}

// derivative returns the first derivative of the Legendre series.
pub fn (p Legendre) derivative() !Legendre {
	ordinary := p.to_polynomial()!.derivative()
	return legendre_from_polynomial(ordinary, p.domain, p.window)
}

// integral returns the antiderivative of the Legendre series with the given integration constant.
pub fn (p Legendre) integral(constant f64) !Legendre {
	ordinary := p.to_polynomial()!.integral(constant)
	return legendre_from_polynomial(ordinary, p.domain, p.window)
}

// roots returns the finite real roots of the Legendre series in ascending order.
pub fn (p Legendre) roots() ![]f64 {
	return p.to_polynomial()!.roots()
}

// add returns the sum of two Legendre series with matching domain and window.
pub fn (p Legendre) add(other Legendre) !Legendre {
	if p.domain != other.domain || p.window != other.window {
		return error('legendre addition requires matching domain and window')
	}
	size := if p.coefficients.len > other.coefficients.len {
		p.coefficients.len
	} else {
		other.coefficients.len
	}
	mut coefficients := []f64{len: size}
	for index in 0 .. size {
		if index < p.coefficients.len {
			coefficients[index] += p.coefficients[index]
		}
		if index < other.coefficients.len {
			coefficients[index] += other.coefficients[index]
		}
	}
	return legendre(coefficients, p.domain, p.window)
}

// mul returns the product of two Legendre series with matching domain and window.
pub fn (p Legendre) mul(other Legendre) !Legendre {
	if p.domain != other.domain || p.window != other.window {
		return error('legendre multiplication requires matching domain and window')
	}
	left := p.to_polynomial()!
	right := other.to_polynomial()!
	return legendre_from_polynomial(left.mul(right), p.domain, p.window)
}

// legendre_from_polynomial converts a power-series Polynomial into the Legendre basis on domain and window.
pub fn legendre_from_polynomial(p Polynomial, domain [2]f64, window [2]f64) !Legendre {
	validate_polynomial_mapping(domain, window, 'legendre_from_polynomial')!
	if p.coefficients.len == 0 {
		return error('legendre_from_polynomial requires at least one coefficient')
	}
	scale := (domain[1] - domain[0]) / (window[1] - window[0])
	offset := domain[0] - window[0] * scale
	if math.is_nan(offset) || math.is_inf(offset, 0) || math.is_nan(scale) || math.is_inf(scale, 0) {
		return error('legendre_from_polynomial: domain mapping overflowed during conversion')
	}
	normalized_polynomial := polynomial(p.coefficients)!
	polynomial_in_window := polynomial_compose_affine(normalized_polynomial, scale, offset)
	degree := polynomial_in_window.degree()
	mut basis := []Polynomial{len: degree + 1}
	basis[0] = Polynomial{ coefficients: [1.0] }
	if degree > 0 {
		basis[1] = Polynomial{ coefficients: [0.0, 1.0] }
	}
	for index in 2 .. degree + 1 {
		first_factor := (2.0 * f64(index) - 1.0) / f64(index)
		second_factor := (f64(index) - 1.0) / f64(index)
		basis[index] = polynomial_multiply_affine(basis[index - 1], first_factor,
			0.0).add(scale_polynomial(basis[index - 2], -second_factor))
	}
	mut residual := polynomial_in_window.coefficients.clone()
	mut coefficients := []f64{len: degree + 1}
	for index := degree; index >= 0; index-- {
		leading := basis[index].coefficients[index]
		coefficients[index] = residual[index] / leading
		for power in 0 .. index + 1 {
			residual[power] -= coefficients[index] * basis[index].coefficients[power]
		}
	}
	for coefficient in coefficients {
		if math.is_nan(coefficient) || math.is_inf(coefficient, 0) {
			return error('legendre_from_polynomial: coefficients overflowed during conversion')
		}
	}
	return legendre(coefficients, domain, window)
}

// legendre_fit computes a least-squares Legendre fit of the given degree over domain and window.
pub fn legendre_fit(x []f64, y []f64, degree int, domain [2]f64, window [2]f64) !Legendre {
	validate_polynomial_mapping(domain, window, 'legendre_fit')!
	mut mapped_x := []f64{len: x.len}
	for index, value in x {
		mapped_x[index] = window[0] + (value - domain[0]) * (window[1] - window[0]) /
			(domain[1] - domain[0])
	}
	fitted := polynomial_fit(mapped_x, y, degree)!
	in_window_basis := legendre_from_polynomial(fitted, window, window)!
	return legendre(in_window_basis.coefficients, domain, window)
}

enum HermiteFamily {
	physicists
	probabilists
}

// Hermite stores physicists' Hermite coefficients in ascending basis order.
pub struct Hermite {
pub:
	coefficients []f64
	domain       [2]f64
	window       [2]f64
}

// hermite constructs a physicists' Hermite series from ascending coefficients and domain/window bounds.
pub fn hermite(coefficients []f64, domain [2]f64, window [2]f64) !Hermite {
	validate_polynomial_mapping(domain, window, 'hermite')!
	return Hermite{
		coefficients: new_orthogonal_coefficients(coefficients, 'hermite')!
		domain:       domain
		window:       window
	}
}

// degree returns the degree of the Hermite series.
pub fn (p Hermite) degree() int {
	return p.coefficients.len - 1
}

// eval evaluates the physicists' Hermite series at scalar x.
pub fn (p Hermite) eval(x f64) f64 {
	mapped_x := map_polynomial_domain(x, p.domain, p.window)
	return hermite_series_eval(p.coefficients, mapped_x, .physicists)
}

// eval_tensor evaluates the physicists' Hermite series elementwise across input.
pub fn (p Hermite) eval_tensor(input &Tensor[f64]) !&Tensor[f64] {
	return input.nmap([input], fn [p] (values []f64, _ []int) f64 {
		return p.eval(values[0])
	})
}

// to_polynomial converts the physicists' Hermite series to an equivalent power-series Polynomial.
pub fn (p Hermite) to_polynomial() !Polynomial {
	return orthogonal_series_to_polynomial(p.coefficients, p.domain, p.window, .physicists,
		'hermite')
}

// derivative returns the first derivative of the physicists' Hermite series.
pub fn (p Hermite) derivative() !Hermite {
	ordinary := p.to_polynomial()!.derivative()
	coefficients := orthogonal_series_from_polynomial(ordinary, p.domain, p.window, .physicists,
		'hermite_from_polynomial')!
	return hermite(coefficients, p.domain, p.window)
}

// integral returns the antiderivative of the physicists' Hermite series with the given integration constant.
pub fn (p Hermite) integral(constant f64) !Hermite {
	ordinary := p.to_polynomial()!.integral(constant)
	coefficients := orthogonal_series_from_polynomial(ordinary, p.domain, p.window, .physicists,
		'hermite_from_polynomial')!
	return hermite(coefficients, p.domain, p.window)
}

// roots returns the finite real roots of the physicists' Hermite series in ascending order.
pub fn (p Hermite) roots() ![]f64 {
	return p.to_polynomial()!.roots()
}

// add returns the sum of two physicists' Hermite series with matching domain and window.
pub fn (p Hermite) add(other Hermite) !Hermite {
	coefficients := add_orthogonal_coefficients(p.coefficients, other.coefficients, p.domain,
		p.window, other.domain, other.window, 'hermite')!
	return hermite(coefficients, p.domain, p.window)
}

// mul returns the product of two physicists' Hermite series with matching domain and window.
pub fn (p Hermite) mul(other Hermite) !Hermite {
	if p.domain != other.domain || p.window != other.window {
		return error('hermite multiplication requires matching domain and window')
	}
	product := p.to_polynomial()!.mul(other.to_polynomial()!)
	coefficients := orthogonal_series_from_polynomial(product, p.domain, p.window, .physicists,
		'hermite_from_polynomial')!
	return hermite(coefficients, p.domain, p.window)
}

// hermite_from_polynomial converts a power-series Polynomial into the physicists' Hermite basis on domain and window.
pub fn hermite_from_polynomial(p Polynomial, domain [2]f64, window [2]f64) !Hermite {
	coefficients := orthogonal_series_from_polynomial(p, domain, window, .physicists,
		'hermite_from_polynomial')!
	return hermite(coefficients, domain, window)
}

// hermite_fit computes a least-squares physicists' Hermite fit of the given degree over domain and window.
pub fn hermite_fit(x []f64, y []f64, degree int, domain [2]f64, window [2]f64) !Hermite {
	coefficients := orthogonal_series_fit(x, y, degree, domain, window, .physicists, 'hermite_fit')!
	return hermite(coefficients, domain, window)
}

// HermiteE stores probabilists' Hermite coefficients in ascending basis order.
pub struct HermiteE {
pub:
	coefficients []f64
	domain       [2]f64
	window       [2]f64
}

// hermite_e constructs a probabilists' HermiteE series from ascending coefficients and domain/window bounds.
pub fn hermite_e(coefficients []f64, domain [2]f64, window [2]f64) !HermiteE {
	validate_polynomial_mapping(domain, window, 'hermite_e')!
	return HermiteE{
		coefficients: new_orthogonal_coefficients(coefficients, 'hermite_e')!
		domain:       domain
		window:       window
	}
}

// degree returns the degree of the HermiteE series.
pub fn (p HermiteE) degree() int {
	return p.coefficients.len - 1
}

// eval evaluates the probabilists' HermiteE series at scalar x.
pub fn (p HermiteE) eval(x f64) f64 {
	mapped_x := map_polynomial_domain(x, p.domain, p.window)
	return hermite_series_eval(p.coefficients, mapped_x, .probabilists)
}

// eval_tensor evaluates the probabilists' HermiteE series elementwise across input.
pub fn (p HermiteE) eval_tensor(input &Tensor[f64]) !&Tensor[f64] {
	return input.nmap([input], fn [p] (values []f64, _ []int) f64 {
		return p.eval(values[0])
	})
}

// to_polynomial converts the probabilists' HermiteE series to an equivalent power-series Polynomial.
pub fn (p HermiteE) to_polynomial() !Polynomial {
	return orthogonal_series_to_polynomial(p.coefficients, p.domain, p.window, .probabilists,
		'hermite_e')
}

// derivative returns the first derivative of the probabilists' HermiteE series.
pub fn (p HermiteE) derivative() !HermiteE {
	ordinary := p.to_polynomial()!.derivative()
	coefficients := orthogonal_series_from_polynomial(ordinary, p.domain, p.window, .probabilists,
		'hermite_e_from_polynomial')!
	return hermite_e(coefficients, p.domain, p.window)
}

// integral returns the antiderivative of the probabilists' HermiteE series with the given integration constant.
pub fn (p HermiteE) integral(constant f64) !HermiteE {
	ordinary := p.to_polynomial()!.integral(constant)
	coefficients := orthogonal_series_from_polynomial(ordinary, p.domain, p.window, .probabilists,
		'hermite_e_from_polynomial')!
	return hermite_e(coefficients, p.domain, p.window)
}

// roots returns the finite real roots of the probabilists' HermiteE series in ascending order.
pub fn (p HermiteE) roots() ![]f64 {
	return p.to_polynomial()!.roots()
}

// add returns the sum of two probabilists' HermiteE series with matching domain and window.
pub fn (p HermiteE) add(other HermiteE) !HermiteE {
	coefficients := add_orthogonal_coefficients(p.coefficients, other.coefficients, p.domain,
		p.window, other.domain, other.window, 'hermite_e')!
	return hermite_e(coefficients, p.domain, p.window)
}

// mul returns the product of two probabilists' HermiteE series with matching domain and window.
pub fn (p HermiteE) mul(other HermiteE) !HermiteE {
	if p.domain != other.domain || p.window != other.window {
		return error('hermite_e multiplication requires matching domain and window')
	}
	product := p.to_polynomial()!.mul(other.to_polynomial()!)
	coefficients := orthogonal_series_from_polynomial(product, p.domain, p.window, .probabilists,
		'hermite_e_from_polynomial')!
	return hermite_e(coefficients, p.domain, p.window)
}

// hermite_e_from_polynomial converts a power-series Polynomial into the probabilists' HermiteE basis on domain and window.
pub fn hermite_e_from_polynomial(p Polynomial, domain [2]f64, window [2]f64) !HermiteE {
	coefficients := orthogonal_series_from_polynomial(p, domain, window, .probabilists,
		'hermite_e_from_polynomial')!
	return hermite_e(coefficients, domain, window)
}

// hermite_e_fit computes a least-squares probabilists' HermiteE fit of the given degree over domain and window.
pub fn hermite_e_fit(x []f64, y []f64, degree int, domain [2]f64, window [2]f64) !HermiteE {
	coefficients := orthogonal_series_fit(x, y, degree, domain, window, .probabilists,
		'hermite_e_fit')!
	return hermite_e(coefficients, domain, window)
}

fn new_orthogonal_coefficients(coefficients []f64, family string) ![]f64 {
	if coefficients.len == 0 {
		return error('${family} requires at least one coefficient')
	}
	mut trimmed := coefficients.clone()
	for trimmed.len > 1 && trimmed[trimmed.len - 1] == 0 {
		trimmed.delete_last()
	}
	return trimmed
}

fn map_polynomial_domain(x f64, domain [2]f64, window [2]f64) f64 {
	return window[0] + (x - domain[0]) * (window[1] - window[0]) / (domain[1] - domain[0])
}

fn hermite_series_eval(coefficients []f64, x f64, family HermiteFamily) f64 {
	if coefficients.len == 1 {
		return coefficients[0]
	}
	mut previous := 1.0
	mut current := if family == .physicists { 2.0 * x } else { x }
	mut result := coefficients[0] + coefficients[1] * current
	for index in 2 .. coefficients.len {
		linear_factor := if family == .physicists { 2.0 } else { 1.0 }
		lower_factor := if family == .physicists {
			2.0 * f64(index - 1)
		} else {
			f64(index - 1)
		}
		next := linear_factor * x * current - lower_factor * previous
		result += coefficients[index] * next
		previous = current
		current = next
	}
	return result
}

fn orthogonal_series_to_polynomial(coefficients []f64, domain [2]f64, window [2]f64, family HermiteFamily, name string) !Polynomial {
	validate_polynomial_mapping(domain, window, name)!
	if coefficients.len == 0 {
		return error('${name}: coefficients must not be empty')
	}
	scale := (window[1] - window[0]) / (domain[1] - domain[0])
	offset := window[0] - domain[0] * scale
	if math.is_nan(offset) || math.is_inf(offset, 0) || math.is_nan(scale) || math.is_inf(scale, 0) {
		return error('${name}: domain mapping overflowed during conversion')
	}
	mut previous := Polynomial{ coefficients: [1.0] }
	mut result := scale_polynomial(previous, coefficients[0])
	if coefficients.len > 1 {
		linear_factor := if family == .physicists { 2.0 } else { 1.0 }
		mut current := Polynomial{
			coefficients: [linear_factor * offset, linear_factor * scale]
		}
		result = result.add(scale_polynomial(current, coefficients[1]))
		for index in 2 .. coefficients.len {
			lower_factor := if family == .physicists {
				2.0 * f64(index - 1)
			} else {
				f64(index - 1)
			}
			next := polynomial_multiply_affine(current, linear_factor * scale,
				linear_factor * offset).add(scale_polynomial(previous, -lower_factor))
			result = result.add(scale_polynomial(next, coefficients[index]))
			previous = current
			current = next
		}
	}
	for coefficient in result.coefficients {
		if math.is_nan(coefficient) || math.is_inf(coefficient, 0) {
			return error('${name}: coefficients overflowed during power-basis conversion')
		}
	}
	return polynomial(result.coefficients)
}

fn orthogonal_series_from_polynomial(p Polynomial, domain [2]f64, window [2]f64, family HermiteFamily, name string) ![]f64 {
	validate_polynomial_mapping(domain, window, name)!
	if p.coefficients.len == 0 {
		return error('${name}: polynomial coefficients must not be empty')
	}
	scale := (domain[1] - domain[0]) / (window[1] - window[0])
	offset := domain[0] - window[0] * scale
	if math.is_nan(offset) || math.is_inf(offset, 0) || math.is_nan(scale) || math.is_inf(scale, 0) {
		return error('${name}: domain mapping overflowed during conversion')
	}
	normalized_polynomial := polynomial(p.coefficients)!
	polynomial_in_window := polynomial_compose_affine(normalized_polynomial, scale, offset)
	degree := polynomial_in_window.degree()
	mut basis := []Polynomial{len: degree + 1}
	basis[0] = Polynomial{ coefficients: [1.0] }
	if degree > 0 {
		linear_factor := if family == .physicists { 2.0 } else { 1.0 }
		basis[1] = Polynomial{ coefficients: [0.0, linear_factor] }
	}
	for index in 2 .. degree + 1 {
		linear_factor := if family == .physicists { 2.0 } else { 1.0 }
		lower_factor := if family == .physicists {
			2.0 * f64(index - 1)
		} else {
			f64(index - 1)
		}
		basis[index] = polynomial_multiply_affine(basis[index - 1], linear_factor,
			0.0).add(scale_polynomial(basis[index - 2], -lower_factor))
	}
	mut residual := polynomial_in_window.coefficients.clone()
	mut coefficients := []f64{len: degree + 1}
	for index := degree; index >= 0; index-- {
		leading := basis[index].coefficients[index]
		coefficients[index] = residual[index] / leading
		for power in 0 .. index + 1 {
			residual[power] -= coefficients[index] * basis[index].coefficients[power]
		}
	}
	for coefficient in coefficients {
		if math.is_nan(coefficient) || math.is_inf(coefficient, 0) {
			return error('${name}: coefficients overflowed during conversion')
		}
	}
	return coefficients
}

fn orthogonal_series_fit(x []f64, y []f64, degree int, domain [2]f64, window [2]f64, family HermiteFamily, name string) ![]f64 {
	validate_polynomial_mapping(domain, window, name)!
	mut mapped_x := []f64{len: x.len}
	for index, value in x {
		mapped_x[index] = map_polynomial_domain(value, domain, window)
	}
	fitted := polynomial_fit(mapped_x, y, degree)!
	return orthogonal_series_from_polynomial(fitted, window, window, family, name)
}

fn add_orthogonal_coefficients(left []f64, right []f64, left_domain [2]f64, left_window [2]f64, right_domain [2]f64, right_window [2]f64, name string) ![]f64 {
	if left_domain != right_domain || left_window != right_window {
		return error('${name} addition requires matching domain and window')
	}
	size := if left.len > right.len { left.len } else { right.len }
	mut coefficients := []f64{len: size}
	for index in 0 .. size {
		if index < left.len {
			coefficients[index] += left[index]
		}
		if index < right.len {
			coefficients[index] += right[index]
		}
	}
	return coefficients
}

fn validate_polynomial_mapping(domain [2]f64, window [2]f64, operation string) ! {
	for value in [domain[0], domain[1], window[0], window[1]] {
		if math.is_nan(value) || math.is_inf(value, 0) {
			return error('${operation}: domain and window bounds must be finite')
		}
	}
	domain_width := domain[1] - domain[0]
	window_width := window[1] - window[0]
	if domain_width == 0 || window_width == 0 || math.is_inf(domain_width, 0)
		|| math.is_inf(window_width, 0) {
		return error('${operation}: domain and window widths must be finite and non-zero')
	}
}

fn polynomial_multiply_affine(p Polynomial, linear f64, constant f64) Polynomial {
	mut coefficients := []f64{len: p.coefficients.len + 1}
	for index, value in p.coefficients {
		coefficients[index] += value * constant
		coefficients[index + 1] += value * linear
	}
	return Polynomial{ coefficients: coefficients }
}

fn polynomial_compose_affine(p Polynomial, linear f64, constant f64) Polynomial {
	mut result := Polynomial{ coefficients: [p.coefficients[p.coefficients.len - 1]] }
	for index := p.coefficients.len - 2; index >= 0; index-- {
		result = polynomial_multiply_affine(result, linear, constant)
		mut coefficients := result.coefficients.clone()
		coefficients[0] += p.coefficients[index]
		result = Polynomial{ coefficients: coefficients }
	}
	return result
}

fn scale_polynomial(p Polynomial, factor f64) Polynomial {
	mut coefficients := p.coefficients.clone()
	for index in 0 .. coefficients.len {
		coefficients[index] *= factor
	}
	return Polynomial{ coefficients: coefficients }
}

// polynomial_fit computes a least-squares power-series fit with a scaled
// Vandermonde matrix and Householder QR.
pub fn polynomial_fit(x []f64, y []f64, degree int) !Polynomial {
	if x.len != y.len || x.len == 0 {
		return error('polynomial_fit requires equally sized non-empty samples')
	}
	if degree < 0 || degree >= x.len {
		return error('polynomial_fit degree must be non-negative and smaller than sample count')
	}
	mut min_x := x[0]
	mut max_x := x[0]
	for value in x {
		if math.is_nan(value) || math.is_inf(value, 0) {
			return error('polynomial_fit requires finite x values')
		}
		min_x = math.min(min_x, value)
		max_x = math.max(max_x, value)
	}
	for value in y {
		if math.is_nan(value) || math.is_inf(value, 0) {
			return error('polynomial_fit requires finite y values')
		}
	}
	center := min_x / 2.0 + max_x / 2.0
	mut scale := math.max(math.abs(min_x - center), math.abs(max_x - center))
	if scale == 0 {
		scale = 1.0
	}
	size := degree + 1
	mut matrix := [][]f64{len: x.len}
	for row, value in x {
		matrix[row] = []f64{len: size}
		normalized_x := (value - center) / scale
		mut monomial := 1.0
		for column in 0 .. size {
			matrix[row][column] = monomial
			monomial *= normalized_x
		}
	}
	mut transformed_y := y.clone()
	for pivot in 0 .. size {
		mut norm_squared := 0.0
		for row in pivot .. x.len {
			norm_squared += matrix[row][pivot] * matrix[row][pivot]
		}
		norm := math.sqrt(norm_squared)
		if norm <= 1e-14 {
			return error('polynomial_fit samples produce a rank-deficient system')
		}
		alpha := if matrix[pivot][pivot] >= 0 {
			-norm
		} else {
			norm
		}
		mut reflector := []f64{len: x.len - pivot}
		reflector[0] = matrix[pivot][pivot] - alpha
		for row in pivot + 1 .. x.len {
			reflector[row - pivot] = matrix[row][pivot]
		}
		mut reflector_norm_squared := 0.0
		for value in reflector {
			reflector_norm_squared += value * value
		}
		for column in pivot + 1 .. size {
			mut dot := 0.0
			for row in pivot .. x.len {
				dot += reflector[row - pivot] * matrix[row][column]
			}
			factor := 2.0 * dot / reflector_norm_squared
			for row in pivot .. x.len {
				matrix[row][column] -= factor * reflector[row - pivot]
			}
		}
		mut dot_y := 0.0
		for row in pivot .. x.len {
			dot_y += reflector[row - pivot] * transformed_y[row]
		}
		factor_y := 2.0 * dot_y / reflector_norm_squared
		for row in pivot .. x.len {
			transformed_y[row] -= factor_y * reflector[row - pivot]
		}
		matrix[pivot][pivot] = alpha
		for row in pivot + 1 .. x.len {
			matrix[row][pivot] = 0.0
		}
	}
	mut normalized_coefficients := []f64{len: size}
	for row := size - 1; row >= 0; row-- {
		normalized_coefficients[row] = transformed_y[row]
		for column in row + 1 .. size {
			normalized_coefficients[row] -= matrix[row][column] * normalized_coefficients[column]
		}
		normalized_coefficients[row] /= matrix[row][row]
	}

	inverse_scale := 1.0 / scale
	offset := -center / scale
	mut coefficients := [normalized_coefficients[size - 1]]
	for index := size - 2; index >= 0; index-- {
		mut expanded := []f64{len: coefficients.len + 1}
		for power, coefficient in coefficients {
			expanded[power] += coefficient * offset
			expanded[power + 1] += coefficient * inverse_scale
		}
		expanded[0] += normalized_coefficients[index]
		coefficients = expanded.clone()
	}
	for coefficient in coefficients {
		if math.is_nan(coefficient) || math.is_inf(coefficient, 0) {
			return error('polynomial_fit coefficients overflowed during conversion to the power basis')
		}
	}
	return polynomial(coefficients)
}

// polyadd adds two polynomials whose coefficients are given in descending
// order of powers, matching NumPy's `numpy.polyadd`.
pub fn polyadd(a []f64, b []f64) ![]f64 {
	n := if a.len > b.len { a.len } else { b.len }
	mut result := []f64{len: n}
	for i in 0 .. n {
		ai := if i < n - a.len { 0.0 } else { a[i - (n - a.len)] }
		bi := if i < n - b.len { 0.0 } else { b[i - (n - b.len)] }
		result[i] = ai + bi
	}
	return result
}

// polysub subtracts polynomial b from a, with descending coefficients.
pub fn polysub(a []f64, b []f64) ![]f64 {
	n := if a.len > b.len { a.len } else { b.len }
	mut result := []f64{len: n}
	for i in 0 .. n {
		ai := if i < n - a.len { 0.0 } else { a[i - (n - a.len)] }
		bi := if i < n - b.len { 0.0 } else { b[i - (n - b.len)] }
		result[i] = ai - bi
	}
	return result
}

// polymul multiplies two polynomials, with descending coefficients.
pub fn polymul(a []f64, b []f64) ![]f64 {
	if a.len == 0 || b.len == 0 {
		return []f64{}
	}
	// Convert to ascending, convolve, convert back.
	mut asc_a := []f64{len: a.len}
	mut asc_b := []f64{len: b.len}
	for i in 0 .. a.len {
		asc_a[i] = a[a.len - 1 - i]
	}
	for i in 0 .. b.len {
		asc_b[i] = b[b.len - 1 - i]
	}
	mut asc_result := []f64{len: asc_a.len + asc_b.len - 1}
	for i in 0 .. asc_a.len {
		for j in 0 .. asc_b.len {
			asc_result[i + j] += asc_a[i] * asc_b[j]
		}
	}
	mut result := []f64{len: asc_result.len}
	for i in 0 .. asc_result.len {
		result[i] = asc_result[asc_result.len - 1 - i]
	}
	return result
}

// polyfromroots returns the coefficients of the polynomial whose roots are the
// given values, matching NumPy's `numpy.poly`. Coefficients are in descending
// order of powers.
pub fn polyfromroots(roots []f64) ![]f64 {
	if roots.len == 0 {
		return [1.0]
	}
	// Start with (x - roots[0]) => ascending [-root, 1].
	mut asc := []f64{len: 2}
	asc[0] = -roots[0]
	asc[1] = 1.0
	for i in 1 .. roots.len {
		// Multiply current polynomial by (x - roots[i]).
		mut factor := []f64{len: 2}
		factor[0] = -roots[i]
		factor[1] = 1.0
		mut next := []f64{len: asc.len + 1}
		for a in 0 .. asc.len {
			for b in 0 .. 2 {
				next[a + b] += asc[a] * factor[b]
			}
		}
		asc = next.clone()
	}
	// Convert ascending to descending.
	mut result := []f64{len: asc.len}
	for i in 0 .. asc.len {
		result[i] = asc[asc.len - 1 - i]
	}
	return result
}

// polydiv divides polynomial a by polynomial b, returning quotient and
// remainder, matching NumPy's `numpy.polydiv`. Coefficients are in
// descending order of powers.
pub fn polydiv(a []f64, b []f64) !([]f64, []f64) {
	if b.len == 0 {
		return error('polydiv: divisor must not be empty')
	}
	// Trim leading zeros.
	mut aa := a.clone()
	mut bb := b.clone()
	for aa.len > 1 && aa[0] == 0.0 {
		aa.delete(0)
	}
	for bb.len > 1 && bb[0] == 0.0 {
		bb.delete(0)
	}
	if bb.len == 1 && bb[0] == 0.0 {
		return error('polydiv: divisor must not be zero')
	}
	if aa.len < bb.len {
		return []f64{len: 1, init: 0.0}, aa
	}
	mut quotient := []f64{len: aa.len - bb.len + 1}
	mut remainder := aa.clone()
	for i in 0 .. quotient.len {
		coef := remainder[i] / bb[0]
		quotient[i] = coef
		for j in 0 .. bb.len {
			remainder[i + j] -= coef * bb[j]
		}
	}
	// Remainder tail (degree < divisor degree).
	mut rem := remainder[quotient.len..].clone()
	if rem.len == 0 {
		rem = []f64{len: 1, init: 0.0}
	}
	// Trim quotient leading zeros? Keep standard.
	return quotient, rem
}

// roots returns the roots of a polynomial whose coefficients are given in
// descending order of powers, matching NumPy's `numpy.roots`.
pub fn roots(coeffs []f64) ![]f64 {
	if coeffs.len == 0 {
		return []f64{}
	}
	// Convert descending to ascending.
	mut ascending := []f64{len: coeffs.len}
	for i in 0 .. coeffs.len {
		ascending[i] = coeffs[coeffs.len - 1 - i]
	}
	poly := polynomial(ascending)!
	return poly.roots()
}
