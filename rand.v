module vtl

import math
import hash
import json2
import rand
import rand.config
import vsl.blas as vsl_blas
import vsl.lapack as vsl_lapack

// RandomGenerator owns an independent pseudorandom stream for reproducible
// experiments that must not modify or depend on V's global random state.
pub struct RandomGenerator {
mut:
	rng    &rand.PRNG
	engine &VTLRandomPRNG
}

// RandomGeneratorState is a versioned snapshot of an independent random stream.
pub struct RandomGeneratorState {
pub:
	version    int
	state      u64
	bytes_left int
	buffer     u64
}

struct VTLRandomPRNG {
mut:
	state      u64
	bytes_left int
	buffer     u64
}

const random_generator_state_version = 1
const random_generator_wyrand_increment = u64(0x2d358dccaa6c78a5)
const random_generator_wyrand_xor = u64(0x8bb84b93962eacc9)

// seed initializes the PRNG state from two 32-bit seed words.
pub fn (mut rng VTLRandomPRNG) seed(seed_data []u32) {
	if seed_data.len != 2 {
		panic('VTLRandomPRNG requires two u32 seed words')
	}
	rng.state = seed_data[0] | (u64(seed_data[1]) << 32)
	rng.bytes_left = 0
	rng.buffer = 0
}

// u8 returns the next pseudorandom unsigned 8-bit integer.
@[inline]
pub fn (mut rng VTLRandomPRNG) u8() u8 {
	if rng.bytes_left >= 1 {
		rng.bytes_left--
		value := u8(rng.buffer)
		rng.buffer >>= 8
		return value
	}
	rng.buffer = rng.u64()
	rng.bytes_left = 7
	value := u8(rng.buffer)
	rng.buffer >>= 8
	return value
}

// u16 returns the next pseudorandom unsigned 16-bit integer.
@[inline]
pub fn (mut rng VTLRandomPRNG) u16() u16 {
	if rng.bytes_left >= 2 {
		rng.bytes_left -= 2
		value := u16(rng.buffer)
		rng.buffer >>= 16
		return value
	}
	answer := rng.u64()
	rng.buffer = answer >> 16
	rng.bytes_left = 6
	return u16(answer)
}

// u32 returns the next pseudorandom unsigned 32-bit integer.
@[inline]
pub fn (mut rng VTLRandomPRNG) u32() u32 {
	if rng.bytes_left >= 4 {
		rng.bytes_left -= 4
		value := u32(rng.buffer)
		rng.buffer >>= 32
		return value
	}
	answer := rng.u64()
	rng.buffer = answer >> 32
	rng.bytes_left = 4
	return u32(answer)
}

// u64 returns the next pseudorandom unsigned 64-bit integer.
@[ignore_overflow; inline]
pub fn (mut rng VTLRandomPRNG) u64() u64 {
	rng.state += random_generator_wyrand_increment
	return hash.wymum(rng.state ^ random_generator_wyrand_xor, rng.state)
}

// block_size returns the PRNG output word size in bits.
@[inline]
pub fn (mut rng VTLRandomPRNG) block_size() int {
	return 64
}

// free satisfies the rand.PRNG interface; VTLRandomPRNG holds no heap resources.
pub fn (mut rng VTLRandomPRNG) free() {
}

// new_random_generator creates an independent generator initialized from seed.
pub fn new_random_generator(seed int) RandomGenerator {
	mut engine := &VTLRandomPRNG{}
	engine.seed([u32(seed), 0])
	mut rng := &rand.PRNG(engine)
	return RandomGenerator{
		rng:    rng
		engine: engine
	}
}

// free releases the generator's underlying pseudorandom engine.
pub fn (mut generator RandomGenerator) free() {
	generator.rng.free()
}

// snapshot captures the generator's exact raw PRNG state for replay.
pub fn (generator &RandomGenerator) snapshot() RandomGeneratorState {
	return RandomGeneratorState{
		version:    random_generator_state_version
		state:      generator.engine.state
		bytes_left: generator.engine.bytes_left
		buffer:     generator.engine.buffer
	}
}

// restore replaces this generator's raw PRNG state with a validated snapshot.
pub fn (mut generator RandomGenerator) restore(state RandomGeneratorState) ! {
	validate_random_generator_state(state)!
	generator.engine.state = state.state
	generator.engine.bytes_left = state.bytes_left
	generator.engine.buffer = state.buffer
}

// serialize returns a versioned JSON snapshot of the generator state.
pub fn (state RandomGeneratorState) serialize() string {
	return json2.encode(state, json2.EncoderOptions{})
}

// random_generator_state_from_json parses and validates a serialized snapshot.
pub fn random_generator_state_from_json(value string) !RandomGeneratorState {
	state := json2.decode[RandomGeneratorState](value, json2.DecoderOptions{})!
	validate_random_generator_state(state)!
	return state
}

// new_random_generator_from_state restores an independent generator snapshot.
pub fn new_random_generator_from_state(state RandomGeneratorState) !RandomGenerator {
	validate_random_generator_state(state)!
	mut engine := &VTLRandomPRNG{
		state:      state.state
		bytes_left: state.bytes_left
		buffer:     state.buffer
	}
	mut rng := &rand.PRNG(engine)
	return RandomGenerator{
		rng:    rng
		engine: engine
	}
}

fn validate_random_generator_state(state RandomGeneratorState) ! {
	if state.version != random_generator_state_version {
		return error('random generator state: unsupported version ${state.version}')
	}
	if state.bytes_left < 0 || state.bytes_left > 7 {
		return error('random generator state: buffered byte count must be between 0 and 7')
	}
}

// uniform returns f64 values in the [minimum, maximum) range.
pub fn (mut generator RandomGenerator) uniform(minimum f64, maximum f64, shape []int) !&Tensor[f64] {
	if maximum < minimum {
		return error('uniform: maximum must be greater than or equal to minimum')
	}
	mut result := zeros[f64](shape, TensorData{})
	for i in 0 .. result.size {
		result.set_nth(i, generator.rng.f64_in_range(minimum, maximum)!)
	}
	return result
}

// integers returns seeded int samples from [low, high).
pub fn (mut generator RandomGenerator) integers(low int, high int, shape []int) !&Tensor[int] {
	return generator.integers_with_endpoint(low, high, shape, false)
}

// integers_with_endpoint returns seeded int samples from [low, high) or
// [low, high] when endpoint is true.
pub fn (mut generator RandomGenerator) integers_with_endpoint(low int, high int, shape []int, endpoint bool) !&Tensor[int] {
	mut upper := high
	if endpoint {
		if high == max_int {
			return error('integers: inclusive upper bound cannot be max_int')
		}
		upper++
	}
	if upper <= low {
		return error('integers: upper bound must be greater than lower bound')
	}
	if low < 0 && upper >= 0 && upper > max_int + low {
		return error('integers: requested range is too wide for the random generator')
	}
	mut result := zeros[int](shape, TensorData{})
	for i in 0 .. result.size {
		result.set_nth(i, int(generator.rng.i64_in_range(i64(low), i64(upper))!))
	}
	return result
}

// normal returns f64 values from a normal distribution with the given parameters.
pub fn (mut generator RandomGenerator) normal(shape []int, params NormalTensorData) !&Tensor[f64] {
	if params.sigma <= 0 {
		return error('normal: sigma must be positive')
	}
	mut result := zeros[f64](shape, TensorData{})
	for i in 0 .. result.size {
		result.set_nth(i, generator.rng.normal(config.NormalConfigStruct{
			mu:    params.mu
			sigma: params.sigma
		})!)
	}
	return result
}

// multivariate_normal draws samples with the requested mean and covariance.
// sample_shape describes the leading sample dimensions; the final output axis
// contains the variables. Positive-semidefinite covariance matrices are
// supported, including singular matrices.
pub fn (mut generator RandomGenerator) multivariate_normal(mean &Tensor[f64], covariance &Tensor[f64], sample_shape []int) !&Tensor[f64] {
	n := mean.shape[0] or { return error('multivariate_normal: mean must be a non-empty vector') }
	sample_count := validate_multivariate_normal_inputs(mean, covariance, sample_shape, n)!
	factor := multivariate_normal_factor(covariance, n)!
	mut standard := zeros[f64]([sample_count, n], TensorData{})
	for i in 0 .. standard.size {
		standard.set_nth(i, generator.rng.normal(config.NormalConfigStruct{})!)
	}
	return transform_multivariate_normal(mean, sample_shape, n, sample_count, factor, standard,
		TensorData{})
}

// multivariate_normal draws samples with the requested mean and covariance
// using VTL's global random stream.
pub fn multivariate_normal(mean &Tensor[f64], covariance &Tensor[f64], sample_shape []int, params TensorData) !&Tensor[f64] {
	n := mean.shape[0] or { return error('multivariate_normal: mean must be a non-empty vector') }
	sample_count := validate_multivariate_normal_inputs(mean, covariance, sample_shape, n)!
	factor := multivariate_normal_factor(covariance, n)!
	mut standard := zeros[f64]([sample_count, n], params)
	for i in 0 .. standard.size {
		standard.set_nth(i, rand.normal(config.NormalConfigStruct{})!)
	}
	return transform_multivariate_normal(mean, sample_shape, n, sample_count, factor, standard,
		params)
}

fn validate_multivariate_normal_inputs(mean &Tensor[f64], covariance &Tensor[f64], sample_shape []int, n int) !int {
	if mean.rank() != 1 || n == 0 {
		return error('multivariate_normal: mean must be a non-empty vector')
	}
	if covariance.rank() != 2 || covariance.shape[0] != n || covariance.shape[1] != n {
		return error('multivariate_normal: covariance must be a square matrix matching the mean length')
	}
	if n > max_int / n {
		return error('multivariate_normal: covariance dimensions are too large')
	}
	mut sample_count := 1
	for dimension in sample_shape {
		if dimension < 0 || (dimension > 0 && sample_count > max_int / dimension) {
			return error('multivariate_normal: sample dimensions must be non-negative and fit in memory')
		}
		sample_count *= dimension
	}
	if sample_count > max_int / n {
		return error('multivariate_normal: sample output is too large')
	}
	for i in 0 .. mean.size {
		value := mean.get_nth(i)
		if math.is_nan(value) || math.is_inf(value, 0) {
			return error('multivariate_normal: mean values must be finite')
		}
	}
	mut scale := 1.0
	for row in 0 .. n {
		for col in 0 .. n {
			a := covariance.get_nth(row * n + col)
			if math.is_nan(a) || math.is_inf(a, 0) {
				return error('multivariate_normal: covariance values must be finite')
			}
			if math.abs(a) > scale {
				scale = math.abs(a)
			}
		}
	}
	for row in 0 .. n {
		for col in row + 1 .. n {
			a := covariance.get_nth(row * n + col)
			b := covariance.get_nth(col * n + row)
			if math.abs(a - b) > 1e-10 * scale {
				return error('multivariate_normal: covariance must be symmetric')
			}
		}
	}
	return sample_count
}

fn multivariate_normal_factor(covariance &Tensor[f64], n int) ![][]f64 {
	mut matrix := [][]f64{len: n, init: []f64{len: n}}
	mut scale := 1.0
	for row in 0 .. n {
		for col in 0 .. n {
			value := 0.5 * (covariance.get_nth(row * n + col) + covariance.get_nth(col * n + row))
			matrix[row][col] = value
			if math.abs(value) > scale {
				scale = math.abs(value)
			}
		}
	}
	eigenvalues := vsl_lapack.syev(mut matrix, .ev_compute, vsl_blas.Uplo.lower)!
	mut factor := [][]f64{len: n, init: []f64{len: n}}
	for component in 0 .. n {
		if eigenvalues[component] < -1e-10 * scale {
			return error('multivariate_normal: covariance must be positive semidefinite')
		}
		eigen_scale := math.sqrt(if eigenvalues[component] > 0 { eigenvalues[component] } else { 0 })
		for row in 0 .. n {
			factor[row][component] = matrix[row][component] * eigen_scale
		}
	}
	return factor
}

fn transform_multivariate_normal(mean &Tensor[f64], sample_shape []int, n int, sample_count int, factor [][]f64, standard &Tensor[f64], params TensorData) !&Tensor[f64] {
	mut output_shape := sample_shape.clone()
	output_shape << n
	mut values := []f64{len: sample_count * n}
	for sample in 0 .. sample_count {
		for row in 0 .. n {
			mut value := mean.get_nth(row)
			for component in 0 .. n {
				value += factor[row][component] * standard.get_nth(sample * n + component)
			}
			values[sample * n + row] = value
		}
	}
	return from_array[f64](values, output_shape, params)
}

// lognormal returns samples whose natural logarithm follows a normal
// distribution with the given mean and standard deviation.
pub fn (mut generator RandomGenerator) lognormal(mean f64, sigma f64, shape []int) !&Tensor[f64] {
	if math.is_nan(mean) || math.is_inf(mean, 0) || sigma < 0 || math.is_nan(sigma)
		|| math.is_inf(sigma, 0) {
		return error('lognormal: mean must be finite and sigma must be finite and non-negative')
	}
	mut result := zeros[f64](shape, TensorData{})
	for i in 0 .. result.size {
		log_value := if sigma == 0 {
			mean
		} else {
			generator.rng.normal(config.NormalConfigStruct{
				mu:    mean
				sigma: sigma
			})!
		}
		result.set_nth(i, math.exp(log_value))
	}
	return result
}

// bernoulli returns bool values sampled with the given probability of true.
pub fn (mut generator RandomGenerator) bernoulli(probability f64, shape []int) !&Tensor[bool] {
	if probability < 0 || probability > 1 {
		return error('bernoulli: probability must be in [0, 1]')
	}
	mut result := zeros[bool](shape, TensorData{})
	for i in 0 .. result.size {
		result.set_nth(i, generator.rng.bernoulli(probability)!)
	}
	return result
}

// binomial returns the number of successful trials in each sample using this
// generator's independent stream.
pub fn (mut generator RandomGenerator) binomial(trials int, probability f64, shape []int) !&Tensor[int] {
	if trials < 0 {
		return error('binomial: trials must be non-negative')
	}
	if probability < 0 || probability > 1 || math.is_nan(probability) || math.is_inf(probability, 0) {
		return error('binomial: probability must be finite and in [0, 1]')
	}
	mut result := zeros[int](shape, TensorData{})
	for i in 0 .. result.size {
		result.set_nth(i, generator.rng.binomial(trials, probability)!)
	}
	return result
}

// negative_binomial counts failures before n successes using this generator's
// independent stream. n is the positive real-valued success threshold and p
// is the success probability for each trial.
pub fn (mut generator RandomGenerator) negative_binomial(n f64, probability f64, shape []int) !&Tensor[int] {
	validate_negative_binomial_parameters(n, probability)!
	mut rng := generator.rng
	mut values := []int{len: size_from_shape(shape)}
	for i in 0 .. values.len {
		values[i] = sample_negative_binomial(n, probability, mut rng)!
	}
	return from_array[int](values, shape)
}

fn validate_negative_binomial_parameters(n f64, probability f64) ! {
	if n <= 0 || math.is_nan(n) || math.is_inf(n, 0) {
		return error('negative_binomial: n must be finite and positive')
	}
	if probability <= 0 || probability > 1 || math.is_nan(probability)
		|| math.is_inf(probability, 0) {
		return error('negative_binomial: probability must be finite and in (0, 1]')
	}
	if probability < 1 {
		scale := (1 - probability) / probability
		if math.is_inf(scale, 0) || scale <= 0 {
			return error('negative_binomial: probability is too small for a finite sample scale')
		}
	}
}

fn sample_negative_binomial(n f64, probability f64, mut rng &rand.PRNG) !int {
	if probability == 1 {
		return 0
	}
	lambda := sample_gamma(n, (1 - probability) / probability, mut rng)!
	validate_poisson_rate(lambda)!
	return sample_poisson(lambda, mut rng)
}

// hypergeometric samples the number of good items in draws made without
// replacement from a population containing ngood good and nbad bad items.
pub fn (mut generator RandomGenerator) hypergeometric(ngood int, nbad int, nsample int, shape []int) !&Tensor[int] {
	validate_hypergeometric_parameters(ngood, nbad, nsample)!
	mut values := []int{len: size_from_shape(shape)}
	log_factorials := hypergeometric_log_factorials_for_sample(ngood, nbad, nsample)
	hrua_config := hypergeometric_sampling_config(ngood, nbad, nsample, log_factorials)
	mut rng := generator.rng
	for sample_index in 0 .. values.len {
		values[sample_index] = sample_hypergeometric_validated(ngood, nbad, nsample,
			hrua_config, mut rng)!
	}
	return from_array[int](values, shape)
}

// multivariate_hypergeometric samples category counts without replacement.
// The final output axis has one count per entry in colors.
pub fn (mut generator RandomGenerator) multivariate_hypergeometric(colors &Tensor[int], nsample int, sample_shape []int) !&Tensor[int] {
	total_population := validate_multivariate_hypergeometric_inputs(colors, nsample, sample_shape)!
	mut output_shape := sample_shape.clone()
	output_shape << colors.size
	mut result := zeros[int](output_shape, TensorData{})
	if colors.size == 0 {
		return result
	}
	log_factorials := hypergeometric_log_factorial_table(total_population)
	mut rng := generator.rng
	sample_count := result.size / colors.size
	for sample_index in 0 .. sample_count {
		mut remaining_population := total_population
		mut remaining_sample := nsample
		offset := sample_index * colors.size
		for category in 0 .. colors.size {
			category_count := colors.get_nth(category)
			if category == colors.size - 1 {
				result.set_nth(offset + category, remaining_sample)
			} else {
				hrua_config := hypergeometric_sampling_config(category_count,
					remaining_population - category_count, remaining_sample, log_factorials)
				selected := sample_hypergeometric_validated(category_count,
					remaining_population - category_count, remaining_sample, hrua_config,
					mut rng)!
				result.set_nth(offset + category, selected)
				remaining_population -= category_count
				remaining_sample -= selected
			}
		}
	}
	return result
}

// multinomial returns category counts for repeated samples from one
// categorical distribution. The final output axis contains the categories.
pub fn (mut generator RandomGenerator) multinomial(trials int, probabilities &Tensor[f64], sample_shape []int) !&Tensor[int] {
	if trials < 0 {
		return error('multinomial: trials must be non-negative')
	}
	if probabilities.size == 0 {
		return error('multinomial: probabilities must not be empty')
	}
	mut values := probabilities.to_array()
	mut total_probability := 0.0
	for probability in values {
		if probability < 0 || math.is_nan(probability) || math.is_inf(probability, 0) {
			return error('multinomial: probabilities must be finite and non-negative')
		}
		total_probability += probability
	}
	if total_probability <= 0 || math.is_inf(total_probability, 0) {
		return error('multinomial: probabilities must have a finite positive sum')
	}
	if math.abs(total_probability - 1.0) > 1e-12 {
		return error('multinomial: probabilities must sum to one')
	}
	for i in 0 .. values.len {
		values[i] /= total_probability
	}
	category_count := values.len
	mut output_shape := sample_shape.clone()
	output_shape << category_count
	mut counts := []int{len: size_from_shape(output_shape)}
	sample_count := size_from_shape(sample_shape)
	for sample in 0 .. sample_count {
		mut remaining_trials := trials
		mut remaining_probability := 1.0
		for category in 0 .. category_count - 1 {
			probability := if remaining_probability <= 0 {
				0.0
			} else {
				values[category] / remaining_probability
			}
			count := generator.rng.binomial(remaining_trials, math.min(probability, 1.0))!
			counts[sample * category_count + category] = count
			remaining_trials -= count
			remaining_probability -= values[category]
		}
		counts[sample * category_count + category_count - 1] = remaining_trials
	}
	return from_array[int](counts, output_shape)
}

// exponential returns f64 samples from an exponential distribution with the
// given positive finite rate using this generator's independent stream.
pub fn (mut generator RandomGenerator) exponential(lambda f64, shape []int) !&Tensor[f64] {
	if lambda <= 0 || math.is_nan(lambda) || math.is_inf(lambda, 0) {
		return error('exponential: lambda must be finite and positive')
	}
	mut result := zeros[f64](shape, TensorData{})
	for i in 0 .. result.size {
		result.set_nth(i, generator.rng.exponential(lambda))
	}
	return result
}

// gumbel returns samples from a Gumbel distribution with the given location
// and non-negative scale using this generator's independent stream.
pub fn (mut generator RandomGenerator) gumbel(location f64, scale f64, shape []int) !&Tensor[f64] {
	validate_location_scale(location, scale, 'gumbel')!
	mut values := []f64{len: size_from_shape(shape), init: location}
	if scale == 0 {
		return from_array[f64](values, shape)
	}
	for i in 0 .. values.len {
		u := open_unit_interval(generator.rng.f64_in_range(0.0, 1.0)!)
		values[i] = sample_gumbel(location, scale, u)
	}
	return from_array[f64](values, shape)
}

// laplace returns samples from a Laplace distribution with the given location
// and non-negative scale using this generator's independent stream.
pub fn (mut generator RandomGenerator) laplace(location f64, scale f64, shape []int) !&Tensor[f64] {
	validate_location_scale(location, scale, 'laplace')!
	mut values := []f64{len: size_from_shape(shape), init: location}
	if scale == 0 {
		return from_array[f64](values, shape)
	}
	for i in 0 .. values.len {
		u := open_unit_interval(generator.rng.f64_in_range(0.0, 1.0)!)
		values[i] = sample_laplace(location, scale, u)
	}
	return from_array[f64](values, shape)
}

// cauchy returns samples from a Cauchy distribution with the given location
// and positive scale using this generator's independent stream.
pub fn (mut generator RandomGenerator) cauchy(location f64, scale f64, shape []int) !&Tensor[f64] {
	validate_cauchy_parameters(location, scale)!
	mut values := []f64{len: size_from_shape(shape)}
	for i in 0 .. values.len {
		u := open_unit_interval(generator.rng.f64_in_range(0.0, 1.0)!)
		values[i] = sample_cauchy(location, scale, u)
	}
	return from_array[f64](values, shape)
}

// wald returns samples from a Wald (inverse Gaussian) distribution with the
// given positive mean and positive scale using this generator's stream.
pub fn (mut generator RandomGenerator) wald(mean f64, scale f64, shape []int) !&Tensor[f64] {
	validate_wald_parameters(mean, scale)!
	mut values := []f64{len: size_from_shape(shape)}
	for i in 0 .. values.len {
		z := generator.rng.normal(config.NormalConfigStruct{})!
		u := open_unit_interval(generator.rng.f64_in_range(0.0, 1.0)!)
		values[i] = sample_wald(mean, scale, z, u)
	}
	return from_array[f64](values, shape)
}

// logistic returns samples from a Logistic distribution with the given
// location and non-negative scale using this generator's independent stream.
pub fn (mut generator RandomGenerator) logistic(location f64, scale f64, shape []int) !&Tensor[f64] {
	validate_location_scale(location, scale, 'logistic')!
	mut values := []f64{len: size_from_shape(shape), init: location}
	if scale == 0 {
		return from_array[f64](values, shape)
	}
	for i in 0 .. values.len {
		u := open_unit_interval(generator.rng.f64_in_range(0.0, 1.0)!)
		values[i] = sample_logistic(location, scale, u)
	}
	return from_array[f64](values, shape)
}

// pareto returns samples from the standard Pareto distribution (minimum zero)
// with the given positive shape parameter and this generator's stream.
pub fn (mut generator RandomGenerator) pareto(shape_parameter f64, shape []int) !&Tensor[f64] {
	validate_pareto_shape(shape_parameter)!
	mut values := []f64{len: size_from_shape(shape)}
	for i in 0 .. values.len {
		u := open_unit_interval(generator.rng.f64_in_range(0.0, 1.0)!)
		values[i] = math.pow(1 - u, -1 / shape_parameter) - 1
	}
	return from_array[f64](values, shape)
}

// power returns samples from NumPy's power distribution on [0, 1] using the
// given positive shape parameter and this generator's independent stream.
pub fn (mut generator RandomGenerator) power(shape_parameter f64, shape []int) !&Tensor[f64] {
	validate_power_shape(shape_parameter)!
	mut values := []f64{len: size_from_shape(shape)}
	exponent := 1 / shape_parameter
	for i in 0 .. values.len {
		u := generator.rng.f64_in_range(0.0, 1.0)!
		values[i] = math.pow(u, exponent)
	}
	return from_array[f64](values, shape)
}

// rayleigh returns samples from a Rayleigh distribution with non-negative
// scale and this generator's independent stream.
pub fn (mut generator RandomGenerator) rayleigh(scale f64, shape []int) !&Tensor[f64] {
	validate_location_scale(0, scale, 'rayleigh')!
	mut values := []f64{len: size_from_shape(shape)}
	if scale == 0 {
		return from_array[f64](values, shape)
	}
	for i in 0 .. values.len {
		u := open_unit_interval(generator.rng.f64_in_range(0.0, 1.0)!)
		values[i] = scale * math.sqrt(-2 * math.log(1 - u))
	}
	return from_array[f64](values, shape)
}

// vonmises returns angles in [-pi, pi) from a circular distribution with the
// given location and non-negative concentration using this generator's stream.
pub fn (mut generator RandomGenerator) vonmises(location f64, concentration f64, shape []int) !&Tensor[f64] {
	validate_vonmises_parameters(location, concentration)!
	mut values := []f64{len: size_from_shape(shape)}
	for i in 0 .. values.len {
		values[i] = sample_vonmises(location, concentration, mut generator.rng)!
	}
	return from_array[f64](values, shape)
}

// vonmises returns angles in [-pi, pi) from VTL's global random stream.
pub fn vonmises(location f64, concentration f64, shape []int, params TensorData) !&Tensor[f64] {
	validate_vonmises_parameters(location, concentration)!
	mut rng := rand.get_current_rng()
	mut values := []f64{len: size_from_shape(shape)}
	for i in 0 .. values.len {
		values[i] = sample_vonmises(location, concentration, mut rng)!
	}
	return from_array[f64](values, shape, params)
}

fn validate_vonmises_parameters(location f64, concentration f64) ! {
	if math.is_nan(location) || math.is_inf(location, 0) || concentration < 0
		|| math.is_nan(concentration) || math.is_inf(concentration, 0) {
		return error('vonmises: location must be finite and concentration must be finite and non-negative')
	}
	if concentration > 1e16 {
		return error('vonmises: concentration above 1e16 exceeds stable sampling precision')
	}
}

fn sample_vonmises(location f64, concentration f64, mut rng &rand.PRNG) !f64 {
	if concentration <= 1e-150 {
		u := open_unit_interval(rng.f64_in_range(0.0, 1.0)!)
		return wrap_vonmises_angle(location + 2 * math.pi * u - math.pi)
	}
	s := math.sqrt(1 + 4 * concentration * concentration)
	a := 1 + s
	b := 2 * a * concentration / ((s + 1) * (a + math.sqrt(2 * a)))
	r := (1 + b * b) / (2 * b)
	for {
		u1 := open_unit_interval(rng.f64_in_range(0.0, 1.0)!)
		z := math.cos(math.pi * u1)
		f := math.max(-1.0, math.min(1.0, (1 + r * z) / (r + z)))
		c := concentration * (r - f)
		u2 := open_unit_interval(rng.f64_in_range(0.0, 1.0)!)
		if c * (2 - c) <= u2 && math.log(c / u2) + 1 - c < 0 {
			continue
		}
		u3 := open_unit_interval(rng.f64_in_range(0.0, 1.0)!)
		direction := if u3 > 0.5 { 1.0 } else { -1.0 }
		return wrap_vonmises_angle(location + direction * math.acos(f))
	}
}

fn wrap_vonmises_angle(angle f64) f64 {
	mut wrapped := math.fmod(angle + math.pi, 2 * math.pi)
	if wrapped < 0 {
		wrapped += 2 * math.pi
	}
	return wrapped - math.pi
}

// triangular returns samples from a triangular distribution defined by its
// left endpoint, mode, right endpoint, and this generator's independent stream.
pub fn (mut generator RandomGenerator) triangular(left f64, mode f64, right f64, shape []int) !&Tensor[f64] {
	validate_triangular_parameters(left, mode, right)!
	mut values := []f64{len: size_from_shape(shape)}
	for i in 0 .. values.len {
		u := open_unit_interval(generator.rng.f64_in_range(0.0, 1.0)!)
		values[i] = sample_triangular(left, mode, right, u)
	}
	return from_array[f64](values, shape)
}

// geometric returns the number of Bernoulli trials needed for the first
// success, independently sampled from this generator. Results start at 1.
pub fn (mut generator RandomGenerator) geometric(probability f64, shape []int) !&Tensor[int] {
	validate_geometric_probability(probability)!
	mut result := zeros[int](shape, TensorData{})
	for i in 0 .. result.size {
		u := generator.rng.f64_in_range(0.0, 1.0)!
		result.set_nth(i, geometric_sample(probability, u))
	}
	return result
}

// zipf samples positive integers from a Zipf distribution on this generator's
// independent stream. The exponent must be finite and greater than one.
pub fn (mut generator RandomGenerator) zipf(exponent f64, shape []int) !&Tensor[int] {
	validate_zipf_exponent(exponent)!
	mut values := []int{len: size_from_shape(shape)}
	mut rng := generator.rng
	for i in 0 .. values.len {
		values[i] = sample_zipf(exponent, mut rng)!
	}
	return from_array[int](values, shape)
}

// logseries samples positive integers from a logarithmic-series distribution.
pub fn (mut generator RandomGenerator) logseries(probability f64, shape []int) !&Tensor[int] {
	validate_logseries_probability(probability)!
	mut values := []int{len: size_from_shape(shape)}
	mut rng := generator.rng
	for i in 0 .. values.len {
		values[i] = sample_logseries(probability, mut rng)!
	}
	return from_array[int](values, shape)
}

// poisson returns integer event counts with the given finite, non-negative
// expected rate using this generator's independent stream.
pub fn (mut generator RandomGenerator) poisson(lambda f64, shape []int) !&Tensor[int] {
	validate_poisson_rate(lambda)!
	mut rng := generator.rng
	mut values := []int{len: size_from_shape(shape)}
	for i in 0 .. values.len {
		values[i] = sample_poisson(lambda, mut rng)!
	}
	return from_array[int](values, shape)
}

fn sample_poisson(lambda f64, mut rng &rand.PRNG) !int {
	if lambda == 0 {
		return 0
	}
	// Knuth's product method is simple and fast when the expected count is small.
	if lambda < 10 {
		limit := math.exp(-lambda)
		mut product := 1.0
		mut count := 0
		for product > limit {
			count++
			product *= rng.f64_in_range(0.0, 1.0)!
		}
		return count - 1
	}
	// Hörmann's PTRS transformed rejection method has constant expected work
	// for large rates, unlike the product method whose cost grows with lambda.
	ptrs := poisson_ptrs_config(lambda)
	for _ in 0 .. 10000 {
		u := rng.f64_in_range(0.0, 1.0)!
		v := rng.f64_in_range(0.0, 1.0)!
		candidate, accepted := sample_poisson_ptrs_candidate(ptrs, u, v)
		if accepted {
			return candidate
		}
	}
	return error('poisson: rejection sampler did not converge')
}

// weibull returns samples from the unit-scale Weibull distribution. The
// positive shape parameter controls the distribution's tail and hazard rate.
pub fn (mut generator RandomGenerator) weibull(shape_parameter f64, shape []int) !&Tensor[f64] {
	if shape_parameter <= 0 || math.is_nan(shape_parameter) || math.is_inf(shape_parameter, 0) {
		return error('weibull: shape parameter must be finite and positive')
	}
	mut values := []f64{len: size_from_shape(shape)}
	for i in 0 .. values.len {
		u := generator.rng.f64_in_range(0.0, 1.0)!
		values[i] = math.pow(-math.log(1.0 - u), 1.0 / shape_parameter)
	}
	return from_array[f64](values, shape)
}

// chi_square returns samples from a chi-square distribution with the given
// positive degrees of freedom.
pub fn (mut generator RandomGenerator) chi_square(degrees_of_freedom f64, shape []int) !&Tensor[f64] {
	validate_degrees_of_freedom(degrees_of_freedom, 'chi_square')!
	mut rng := generator.rng
	mut values := []f64{len: size_from_shape(shape)}
	for i in 0 .. values.len {
		values[i] = sample_gamma(degrees_of_freedom / 2, 2, mut rng)!
	}
	return from_array[f64](values, shape)
}

// noncentral_chi_square returns samples from a noncentral chi-square
// distribution using this generator's independent stream.
pub fn (mut generator RandomGenerator) noncentral_chi_square(degrees_of_freedom f64, noncentrality f64, shape []int) !&Tensor[f64] {
	validate_noncentral_distribution_parameters(degrees_of_freedom, noncentrality,
		'noncentral_chi_square')!
	mut rng := generator.rng
	mut values := []f64{len: size_from_shape(shape)}
	for i in 0 .. values.len {
		values[i] = sample_noncentral_chi_square(degrees_of_freedom, noncentrality, mut rng)!
	}
	return from_array[f64](values, shape)
}

// student_t returns samples from the standard Student's t distribution.
pub fn (mut generator RandomGenerator) student_t(degrees_of_freedom f64, shape []int) !&Tensor[f64] {
	validate_degrees_of_freedom(degrees_of_freedom, 'student_t')!
	mut rng := generator.rng
	mut values := []f64{len: size_from_shape(shape)}
	for i in 0 .. values.len {
		normal_sample := rng.normal(config.NormalConfigStruct{})!
		chi_square_sample := sample_gamma(degrees_of_freedom / 2, 2, mut rng)!
		if chi_square_sample <= 0 {
			return error('student_t: sampled chi-square value underflowed to zero')
		}
		values[i] = normal_sample / math.sqrt(chi_square_sample / degrees_of_freedom)
	}
	return from_array[f64](values, shape)
}

// f_distribution returns samples from an F distribution with the specified
// numerator and denominator degrees of freedom.
pub fn (mut generator RandomGenerator) f_distribution(numerator_df f64, denominator_df f64, shape []int) !&Tensor[f64] {
	validate_degrees_of_freedom(numerator_df, 'f_distribution')!
	validate_degrees_of_freedom(denominator_df, 'f_distribution')!
	mut rng := generator.rng
	mut values := []f64{len: size_from_shape(shape)}
	for i in 0 .. values.len {
		numerator := sample_gamma(numerator_df / 2, 2, mut rng)!
		denominator := sample_gamma(denominator_df / 2, 2, mut rng)!
		if denominator <= 0 {
			return error('f_distribution: sampled denominator underflowed to zero')
		}
		values[i] = (numerator / numerator_df) / (denominator / denominator_df)
	}
	return from_array[f64](values, shape)
}

// noncentral_f returns samples from a noncentral F distribution.
pub fn (mut generator RandomGenerator) noncentral_f(numerator_df f64, denominator_df f64, noncentrality f64, shape []int) !&Tensor[f64] {
	validate_degrees_of_freedom(denominator_df, 'noncentral_f')!
	validate_noncentral_distribution_parameters(numerator_df, noncentrality, 'noncentral_f')!
	mut rng := generator.rng
	mut values := []f64{len: size_from_shape(shape)}
	for i in 0 .. values.len {
		numerator := sample_noncentral_chi_square(numerator_df, noncentrality, mut rng)!
		denominator := sample_gamma(denominator_df / 2, 2, mut rng)!
		if denominator <= 0 {
			return error('noncentral_f: sampled denominator underflowed to zero')
		}
		values[i] = (numerator / numerator_df) / (denominator / denominator_df)
	}
	return from_array[f64](values, shape)
}

fn validate_degrees_of_freedom(degrees_of_freedom f64, distribution string) ! {
	if degrees_of_freedom <= 0 || math.is_nan(degrees_of_freedom)
		|| math.is_inf(degrees_of_freedom, 0) {
		return error('${distribution}: degrees of freedom must be finite and positive')
	}
}

// choice samples values from a tensor's flattened logical order. Without
// replacement, selected positions are unique; the same value may still occur
// more than once in the population.
pub fn (mut generator RandomGenerator) choice[T](population &Tensor[T], size int, replace bool) !&Tensor[T] {
	if population.size == 0 {
		return error('choice: population must not be empty')
	}
	if size < 0 {
		return error('choice: sample size must be non-negative')
	}
	if !replace && size > population.size {
		return error('choice: cannot sample more positions than the population without replacement')
	}
	mut selected := []T{len: size}
	if replace {
		for i in 0 .. size {
			index := int(generator.rng.f64_in_range(0.0, f64(population.size))!)
			selected[i] = population.get_nth(index)
		}
	} else {
		mut positions := []int{len: population.size}
		for index in 0 .. population.size {
			positions[index] = index
		}
		for i in 0 .. size {
			offset := int(generator.rng.f64_in_range(0.0, f64(population.size - i))!)
			selected_position := i + offset
			positions[i], positions[selected_position] = positions[selected_position], positions[i]
			selected[i] = population.get_nth(positions[i])
		}
	}
	return from_1d[T](selected)
}

// choice_weighted samples values from a tensor's flattened logical order in
// proportion to non-negative weights. Without replacement, each selected
// position is removed from the remaining weight distribution.
pub fn (mut generator RandomGenerator) choice_weighted[T](population &Tensor[T], weights &Tensor[f64], size int, replace bool) !&Tensor[T] {
	if population.size == 0 {
		return error('choice_weighted: population must not be empty')
	}
	if weights.size != population.size {
		return error('choice_weighted: weights must match the flattened population size')
	}
	if size < 0 {
		return error('choice_weighted: sample size must be non-negative')
	}
	if !replace && size > population.size {
		return error('choice_weighted: cannot sample more positions than the population without replacement')
	}
	mut remaining := weights.to_array()
	mut total_weight := 0.0
	mut positive_weights := 0
	for weight in remaining {
		if weight < 0 || math.is_nan(weight) || math.is_inf(weight, 0) {
			return error('choice_weighted: weights must be finite and non-negative')
		}
		total_weight += weight
		if weight > 0 {
			positive_weights++
		}
	}
	if total_weight <= 0 || math.is_inf(total_weight, 0) {
		return error('choice_weighted: weights must have a finite positive sum')
	}
	if !replace && size > positive_weights {
		return error('choice_weighted: not enough positive weights for sampling without replacement')
	}
	mut selected := []T{len: size}
	for draw in 0 .. size {
		threshold := generator.rng.f64_in_range(0.0, total_weight)!
		mut cumulative := 0.0
		mut selected_index := -1
		for index, weight in remaining {
			if weight <= 0 {
				continue
			}
			cumulative += weight
			if threshold < cumulative {
				selected_index = index
				break
			}
		}
		if selected_index < 0 {
			for index, weight in remaining {
				if weight > 0 {
					selected_index = index
				}
			}
		}
		selected[draw] = population.get_nth(selected_index)
		if !replace {
			total_weight -= remaining[selected_index]
			remaining[selected_index] = 0
		}
	}
	return from_1d[T](selected)
}

// choice_axis samples complete slices along axis and replaces that axis by size.
pub fn (mut generator RandomGenerator) choice_axis[T](population &Tensor[T], size int, axis int, replace bool) !&Tensor[T] {
	axis_index := random_sampling_axis(population, axis, 'choice_axis')!
	mut positions := []int{len: population.shape[axis_index]}
	for index in 0 .. positions.len {
		positions[index] = index
	}
	position_tensor := from_1d[int](positions)!
	selected := generator.choice[int](position_tensor, size, replace)!
	return population.take(selected.to_array(), axis_index)
}

// choice_weighted_axis samples complete slices in proportion to non-negative
// axis weights and replaces that axis by size.
pub fn (mut generator RandomGenerator) choice_weighted_axis[T](population &Tensor[T], weights &Tensor[f64], size int, axis int, replace bool) !&Tensor[T] {
	axis_index := random_sampling_axis(population, axis, 'choice_weighted_axis')!
	if weights.rank() != 1 || weights.shape[0] != population.shape[axis_index] {
		return error('choice_weighted_axis: weights must be one-dimensional and match the selected axis')
	}
	mut positions := []int{len: population.shape[axis_index]}
	for index in 0 .. positions.len {
		positions[index] = index
	}
	position_tensor := from_1d[int](positions)!
	selected := generator.choice_weighted[int](position_tensor, weights, size, replace)!
	return population.take(selected.to_array(), axis_index)
}

fn random_sampling_axis[T](population &Tensor[T], axis int, operation string) !int {
	rank := population.rank()
	if rank == 0 {
		return error('${operation}: population must have at least one dimension')
	}
	axis_index := if axis < 0 { axis + rank } else { axis }
	if axis_index < 0 || axis_index >= rank {
		return error('${operation}: axis ${axis} is out of range for rank ${rank}')
	}
	if population.shape[axis_index] == 0 {
		return error('${operation}: selected axis must not be empty')
	}
	return axis_index
}

// permutation returns the integers in [0, size) in a seeded random order.
pub fn (mut generator RandomGenerator) permutation(size int) !&Tensor[int] {
	if size < 0 {
		return error('permutation: size must be non-negative')
	}
	mut values := []int{len: size}
	for i in 0 .. size {
		values[i] = i
	}
	for i := size - 1; i > 0; i-- {
		j := int(generator.rng.f64_in_range(0.0, f64(i + 1))!)
		values[i], values[j] = values[j], values[i]
	}
	return from_1d[int](values)
}

// permutation_tensor returns a copy with rows shuffled along the first axis,
// matching NumPy's permutation behavior for an N-dimensional array.
pub fn (mut generator RandomGenerator) permutation_tensor[T](input &Tensor[T]) !&Tensor[T] {
	if input.rank() == 0 {
		return error('permutation_tensor: input must have at least one dimension')
	}
	indices := generator.permutation(input.shape[0])!
	return input.take(indices.to_array(), 0)
}

// permutation_axis returns a copy with slices shuffled along the selected axis.
// Negative axes are accepted, matching Tensor.take and NumPy's axis convention.
pub fn (mut generator RandomGenerator) permutation_axis[T](input &Tensor[T], axis int) !&Tensor[T] {
	rank := input.rank()
	if rank == 0 {
		return error('permutation_axis: input must have at least one dimension')
	}
	axis_index := if axis < 0 { axis + rank } else { axis }
	if axis_index < 0 || axis_index >= rank {
		return error('permutation_axis: axis ${axis} is out of range for rank ${rank}')
	}
	indices := generator.permutation(input.shape[axis_index])!
	return input.take(indices.to_array(), axis_index)
}

// gamma returns samples from a Gamma distribution using this generator's
// independent stream. `alpha` is the shape and `scale` is the scale parameter.
pub fn (mut generator RandomGenerator) gamma(alpha f64, scale f64, shape []int) !&Tensor[f64] {
	validate_gamma_parameters(alpha, scale)!
	mut rng := generator.rng
	mut values := []f64{len: size_from_shape(shape)}
	for i in 0 .. values.len {
		values[i] = sample_gamma(alpha, scale, mut rng)!
	}
	return from_array[f64](values, shape)
}

fn validate_gamma_parameters(alpha f64, scale f64) ! {
	if alpha <= 0 || scale <= 0 || math.is_nan(alpha) || math.is_inf(alpha, 0)
		|| math.is_nan(scale) || math.is_inf(scale, 0) {
		return error('gamma: alpha and scale must be finite and positive')
	}
}

fn sample_gamma(alpha f64, scale f64, mut rng &rand.PRNG) !f64 {
	shape := if alpha < 1 { alpha + 1 } else { alpha }
	d := shape - 1.0 / 3.0
	c := 1.0 / math.sqrt(9 * d)
	for _ in 0 .. 10000 {
		x := rng.normal(config.NormalConfigStruct{})!
		if 1 + c * x <= 0 {
			continue
		}
		u := rng.f64_in_range(0.0, 1.0)!
		mut sample, accepted := gamma_candidate(d, c, x, u)
		if accepted {
			if alpha < 1 {
				sample *= math.pow(rng.f64_in_range(0.0, 1.0)!, 1 / alpha)
			}
			return sample * scale
		}
	}
	return error('gamma: rejection sampler did not converge')
}

fn validate_noncentral_distribution_parameters(degrees_of_freedom f64, noncentrality f64, distribution string) ! {
	validate_degrees_of_freedom(degrees_of_freedom, distribution)!
	if noncentrality < 0 || math.is_nan(noncentrality) || math.is_inf(noncentrality, 0) {
		return error('${distribution}: noncentrality must be finite and non-negative')
	}
	if degrees_of_freedom <= 1 && noncentrality / 2 >= f64(max_int) {
		return error('${distribution}: noncentrality is too large for the Poisson sampler')
	}
}

fn sample_noncentral_chi_square(degrees_of_freedom f64, noncentrality f64, mut rng &rand.PRNG) !f64 {
	if noncentrality == 0 {
		return sample_gamma(degrees_of_freedom / 2, 2, mut rng)
	}
	if degrees_of_freedom > 1 {
		central := sample_gamma((degrees_of_freedom - 1) / 2, 2, mut rng)!
		normal_sample := rng.normal(config.NormalConfigStruct{})!
		shifted := normal_sample + math.sqrt(noncentrality)
		return central + shifted * shifted
	}
	poisson_count := sample_poisson(noncentrality / 2, mut rng)!
	effective_degrees_of_freedom := degrees_of_freedom + 2 * f64(poisson_count)
	return sample_gamma(effective_degrees_of_freedom / 2, 2, mut rng)
}

fn gamma_candidate(d f64, c f64, x f64, uniform_value f64) (f64, bool) {
	base := 1 + c * x
	if base <= 0 {
		return 0, false
	}
	v := base * base * base
	if uniform_value < 1 - 0.0331 * x * x * x * x
		|| math.log(uniform_value) < 0.5 * x * x + d * (1 - v + math.log(v)) {
		return d * v, true
	}
	return 0, false
}

// beta returns samples from a Beta distribution using this generator's
// independent stream. `alpha` and `beta` are the two positive shape parameters.
pub fn (mut generator RandomGenerator) beta(alpha f64, beta f64, shape []int) !&Tensor[f64] {
	validate_gamma_parameters(alpha, 1)!
	validate_gamma_parameters(beta, 1)!
	mut rng := generator.rng
	mut values := []f64{len: size_from_shape(shape)}
	for i in 0 .. values.len {
		x := sample_gamma(alpha, 1, mut rng)!
		y := sample_gamma(beta, 1, mut rng)!
		if x + y == 0 {
			return error('beta: sampled gamma values underflowed to zero')
		}
		values[i] = x / (x + y)
	}
	return from_array[f64](values, shape)
}

// dirichlet returns samples from a Dirichlet distribution. The final output
// axes match the concentration tensor's shape; sample_shape is prepended.
pub fn (mut generator RandomGenerator) dirichlet[T](alpha &Tensor[T], sample_shape []int) !&Tensor[f64] {
	if alpha.rank() != 1 || alpha.size == 0 {
		return error('dirichlet: concentration parameters must be a non-empty vector')
	}
	for dimension in sample_shape {
		if dimension < 0 {
			return error('dirichlet: sample dimensions must be non-negative')
		}
	}
	mut concentrations := []f64{len: alpha.size}
	for i in 0 .. alpha.size {
		value := td(alpha.get_nth(i)).f64()
		if value <= 0 || math.is_nan(value) || math.is_inf(value, 0) {
			return error('dirichlet: concentration parameters must be finite and positive')
		}
		concentrations[i] = value
	}
	mut output_shape := sample_shape.clone()
	output_shape << alpha.size
	sample_count := size_from_shape(sample_shape)
	mut values := []f64{len: sample_count * alpha.size}
	mut rng := generator.rng
	for sample in 0 .. sample_count {
		start := sample * alpha.size
		mut total := 0.0
		for category, concentration in concentrations {
			values[start + category] = sample_gamma(concentration, 1.0, mut rng)!
			total += values[start + category]
		}
		if total == 0 || math.is_inf(total, 0) {
			return error('dirichlet: sampled gamma values could not be normalized')
		}
		for category in 0 .. alpha.size {
			values[start + category] /= total
		}
	}
	return from_array[f64](values, output_shape)
}

// bernoulli returns a tensor of bernoulli random variables.
pub fn bernoulli[T](prob f64, shape []int, params TensorData) &Tensor[T] {
	mut t := zeros[T](shape, params)
	mut iter := t.iterator()
	for {
		_, i := iter.next() or { break }
		rand_value := cast[T](rand.bernoulli(prob) or { 0.0 })
		t.set(i, rand_value)
	}
	return t
}

// binomial returns a tensor of binomial random variables.
pub fn binomial[T](n int, prob f64, shape []int, params TensorData) !&Tensor[T] {
	mut t := zeros[T](shape, params)
	mut iter := t.iterator()
	for {
		_, i := iter.next() or { break }
		rand_value := cast[T](rand.binomial(n, prob) or { return err })
		t.set(i, rand_value)
	}
	return t
}

// exponential returns a tensor of exponential random variables.
pub fn exponential[T](lambda f64, shape []int, params TensorData) &Tensor[T] {
	mut t := zeros[T](shape, params)
	mut iter := t.iterator()
	for {
		_, i := iter.next() or { break }
		rand_value := cast[T](rand.exponential(lambda))
		t.set(i, rand_value)
	}
	return t
}

// gumbel returns samples from a Gumbel distribution using VTL's global stream.
pub fn gumbel(location f64, scale f64, shape []int, params TensorData) !&Tensor[f64] {
	validate_location_scale(location, scale, 'gumbel')!
	mut values := []f64{len: size_from_shape(shape), init: location}
	if scale == 0 {
		return from_array[f64](values, shape, params)
	}
	for i in 0 .. values.len {
		u := open_unit_interval(rand.f64_in_range(0.0, 1.0)!)
		values[i] = sample_gumbel(location, scale, u)
	}
	return from_array[f64](values, shape, params)
}

// laplace returns samples from a Laplace distribution using VTL's global stream.
pub fn laplace(location f64, scale f64, shape []int, params TensorData) !&Tensor[f64] {
	validate_location_scale(location, scale, 'laplace')!
	mut values := []f64{len: size_from_shape(shape), init: location}
	if scale == 0 {
		return from_array[f64](values, shape, params)
	}
	for i in 0 .. values.len {
		u := open_unit_interval(rand.f64_in_range(0.0, 1.0)!)
		values[i] = sample_laplace(location, scale, u)
	}
	return from_array[f64](values, shape, params)
}

// cauchy returns samples from a Cauchy distribution using VTL's global stream.
pub fn cauchy(location f64, scale f64, shape []int, params TensorData) !&Tensor[f64] {
	validate_cauchy_parameters(location, scale)!
	mut values := []f64{len: size_from_shape(shape)}
	for i in 0 .. values.len {
		u := open_unit_interval(rand.f64_in_range(0.0, 1.0)!)
		values[i] = sample_cauchy(location, scale, u)
	}
	return from_array[f64](values, shape, params)
}

// wald returns samples from a Wald (inverse Gaussian) distribution using
// VTL's global stream.
pub fn wald(mean f64, scale f64, shape []int, params TensorData) !&Tensor[f64] {
	validate_wald_parameters(mean, scale)!
	mut values := []f64{len: size_from_shape(shape)}
	for i in 0 .. values.len {
		z := rand.normal(config.NormalConfigStruct{})!
		u := open_unit_interval(rand.f64_in_range(0.0, 1.0)!)
		values[i] = sample_wald(mean, scale, z, u)
	}
	return from_array[f64](values, shape, params)
}

// logistic returns samples from a Logistic distribution using VTL's global stream.
pub fn logistic(location f64, scale f64, shape []int, params TensorData) !&Tensor[f64] {
	validate_location_scale(location, scale, 'logistic')!
	mut values := []f64{len: size_from_shape(shape), init: location}
	if scale == 0 {
		return from_array[f64](values, shape, params)
	}
	for i in 0 .. values.len {
		u := open_unit_interval(rand.f64_in_range(0.0, 1.0)!)
		values[i] = sample_logistic(location, scale, u)
	}
	return from_array[f64](values, shape, params)
}

// pareto returns standard Pareto samples (minimum zero) using VTL's global stream.
pub fn pareto(shape_parameter f64, shape []int, params TensorData) !&Tensor[f64] {
	validate_pareto_shape(shape_parameter)!
	mut values := []f64{len: size_from_shape(shape)}
	for i in 0 .. values.len {
		u := open_unit_interval(rand.f64_in_range(0.0, 1.0)!)
		values[i] = math.pow(1 - u, -1 / shape_parameter) - 1
	}
	return from_array[f64](values, shape, params)
}

// power returns samples from NumPy's power distribution on [0, 1] using VTL's global stream.
pub fn power(shape_parameter f64, shape []int, params TensorData) !&Tensor[f64] {
	validate_power_shape(shape_parameter)!
	mut values := []f64{len: size_from_shape(shape)}
	exponent := 1 / shape_parameter
	for i in 0 .. values.len {
		u := rand.f64_in_range(0.0, 1.0)!
		values[i] = math.pow(u, exponent)
	}
	return from_array[f64](values, shape, params)
}

// rayleigh returns samples from a Rayleigh distribution using VTL's global stream.
pub fn rayleigh(scale f64, shape []int, params TensorData) !&Tensor[f64] {
	validate_location_scale(0, scale, 'rayleigh')!
	mut values := []f64{len: size_from_shape(shape)}
	if scale > 0 {
		for i in 0 .. values.len {
			u := open_unit_interval(rand.f64_in_range(0.0, 1.0)!)
			values[i] = scale * math.sqrt(-2 * math.log(1 - u))
		}
	}
	return from_array[f64](values, shape, params)
}

// triangular returns samples from a triangular distribution using VTL's global stream.
pub fn triangular(left f64, mode f64, right f64, shape []int, params TensorData) !&Tensor[f64] {
	validate_triangular_parameters(left, mode, right)!
	mut values := []f64{len: size_from_shape(shape)}
	for i in 0 .. values.len {
		u := open_unit_interval(rand.f64_in_range(0.0, 1.0)!)
		values[i] = sample_triangular(left, mode, right, u)
	}
	return from_array[f64](values, shape, params)
}

fn validate_location_scale(location f64, scale f64, distribution string) ! {
	if math.is_nan(location) || math.is_inf(location, 0) || scale < 0 || math.is_nan(scale)
		|| math.is_inf(scale, 0) {
		return error('${distribution}: location must be finite and scale must be finite and non-negative')
	}
}

fn validate_pareto_shape(shape_parameter f64) ! {
	if shape_parameter <= 0 || math.is_nan(shape_parameter) || math.is_inf(shape_parameter, 0) {
		return error('pareto: shape parameter must be finite and positive')
	}
}

fn validate_power_shape(shape_parameter f64) ! {
	if shape_parameter <= 0 || math.is_nan(shape_parameter) || math.is_inf(shape_parameter, 0) {
		return error('power: shape parameter must be finite and positive')
	}
}

fn validate_triangular_parameters(left f64, mode f64, right f64) ! {
	if math.is_nan(left) || math.is_inf(left, 0) || math.is_nan(mode) || math.is_inf(mode, 0)
		|| math.is_nan(right) || math.is_inf(right, 0) || left >= right || mode < left
		|| mode > right {
		return error('triangular: parameters must be finite and satisfy left < right and left <= mode <= right')
	}
}

fn open_unit_interval(value f64) f64 {
	if value <= 0 {
		return 2.220446049250313e-16
	}
	if value >= 1 {
		return 0.9999999999999999
	}
	return value
}

fn sample_gumbel(location f64, scale f64, uniform_value f64) f64 {
	return location - scale * math.log(-math.log(uniform_value))
}

fn sample_laplace(location f64, scale f64, uniform_value f64) f64 {
	if uniform_value < 0.5 {
		return location + scale * math.log(2 * uniform_value)
	}
	return location - scale * math.log(2 * (1 - uniform_value))
}

fn sample_logistic(location f64, scale f64, uniform_value f64) f64 {
	return location + scale * math.log(uniform_value / (1 - uniform_value))
}

fn validate_cauchy_parameters(location f64, scale f64) ! {
	if math.is_nan(location) || math.is_inf(location, 0) || scale <= 0 || math.is_nan(scale)
		|| math.is_inf(scale, 0) {
		return error('cauchy: location must be finite and scale must be finite and positive')
	}
}

fn validate_wald_parameters(mean f64, scale f64) ! {
	if mean <= 0 || math.is_nan(mean) || math.is_inf(mean, 0) || scale <= 0
		|| math.is_nan(scale) || math.is_inf(scale, 0) {
		return error('wald: mean and scale must be finite and positive')
	}
}

fn sample_cauchy(location f64, scale f64, uniform_value f64) f64 {
	return location + scale * math.tan(math.pi * (uniform_value - 0.5))
}

// sample_wald applies the Michael-Schucany-Haas algorithm for the inverse
// Gaussian distribution with the given mean and scale (shape) parameters.
fn sample_wald(mean f64, scale f64, standard_normal f64, uniform_value f64) f64 {
	y := standard_normal * standard_normal
	x := mean + (mean * mean * y) / (2 * scale) -
		(mean / (2 * scale)) * math.sqrt(4 * mean * scale * y + mean * mean * y * y)
	if uniform_value <= mean / (mean + x) {
		return x
	}
	return mean * mean / x
}

fn sample_triangular(left f64, mode f64, right f64, uniform_value f64) f64 {
	interval_width := right - left
	mode_fraction := (mode - left) / interval_width
	if uniform_value < mode_fraction {
		return left + math.sqrt(uniform_value * interval_width * (mode - left))
	}
	return right - math.sqrt((1 - uniform_value) * interval_width * (right - mode))
}

// geometric returns the number of Bernoulli trials needed for the first
// success, sampled from V's global random stream. Results start at 1.
pub fn geometric(probability f64, shape []int, params TensorData) !&Tensor[int] {
	validate_geometric_probability(probability)!
	mut result := zeros[int](shape, params)
	for i in 0 .. result.size {
		u := rand.f64_in_range(0.0, 1.0)!
		result.set_nth(i, geometric_sample(probability, u))
	}
	return result
}

// zipf samples positive integers from a Zipf distribution on VTL's global RNG.
pub fn zipf(exponent f64, shape []int, params TensorData) !&Tensor[int] {
	validate_zipf_exponent(exponent)!
	mut result := zeros[int](shape, params)
	mut rng := rand.get_current_rng()
	for i in 0 .. result.size {
		result.set_nth(i, sample_zipf(exponent, mut rng)!)
	}
	return result
}

// logseries samples positive integers from a logarithmic-series distribution
// using VTL's global random stream.
pub fn logseries(probability f64, shape []int, params TensorData) !&Tensor[int] {
	validate_logseries_probability(probability)!
	mut result := zeros[int](shape, params)
	mut rng := rand.get_current_rng()
	for i in 0 .. result.size {
		result.set_nth(i, sample_logseries(probability, mut rng)!)
	}
	return result
}

// negative_binomial counts failures before n successes on VTL's global
// random stream. n may be any finite positive real value.
pub fn negative_binomial(n f64, probability f64, shape []int, params TensorData) !&Tensor[int] {
	validate_negative_binomial_parameters(n, probability)!
	mut result := zeros[int](shape, params)
	for i in 0 .. result.size {
		result.set_nth(i, sample_negative_binomial_global(n, probability)!)
	}
	return result
}

fn sample_negative_binomial_global(n f64, probability f64) !int {
	if probability == 1 {
		return 0
	}
	lambda := sample_gamma_global(n, (1 - probability) / probability)!
	validate_poisson_rate(lambda)!
	return sample_poisson_global(lambda)
}

fn validate_geometric_probability(probability f64) ! {
	if probability <= 0 || probability > 1 || math.is_nan(probability) || math.is_inf(probability,
		0) {
		return error('geometric: probability must be finite and in (0, 1]')
	}
}

fn validate_zipf_exponent(exponent f64) ! {
	if exponent <= 1 || math.is_nan(exponent) || math.is_inf(exponent, 0) {
		return error('zipf: exponent must be finite and greater than one')
	}
}

fn sample_zipf(exponent f64, mut rng &rand.PRNG) !int {
	if exponent >= 1025 {
		// Avoid overflow in 2^(a-1); the probability of a value above one is negligible.
		return 1
	}
	exponent_minus_one := exponent - 1.0
	b := math.pow(2.0, exponent_minus_one)
	minimum_uniform := math.pow(f64(max_int), -exponent_minus_one)
	for _ in 0 .. 10000 {
		u01 := rng.f64_in_range(0.0, 1.0)!
		u := u01 * minimum_uniform + (1.0 - u01)
		v := rng.f64_in_range(0.0, 1.0)!
		x := math.floor(math.pow(u, -1.0 / exponent_minus_one))
		if x >= f64(max_int) || x < 1.0 {
			continue
		}
		t := math.pow(1.0 + 1.0 / x, exponent_minus_one)
		if v * x * (t - 1.0) / (b - 1.0) <= t / b {
			return int(x)
		}
	}
	return error('zipf: rejection sampler did not converge')
}

fn validate_logseries_probability(probability f64) ! {
	if probability <= 0 || probability >= 1 || math.is_nan(probability) || math.is_inf(probability,
		0) {
		return error('logseries: probability must be finite and in (0, 1)')
	}
}

fn sample_logseries(probability f64, mut rng &rand.PRNG) !int {
	log_one_minus_probability := math.log1p(-probability)
	for _ in 0 .. 10000 {
		v := rng.f64_in_range(0.0, 1.0)!
		if v >= probability {
			return 1
		}
		u := rng.f64_in_range(0.0, 1.0)!
		q := -math.expm1(log_one_minus_probability * u)
		if v <= q * q {
			if v == 0 || q == 0 {
				continue
			}
			candidate := math.floor(1.0 + math.log(v) / math.log(q))
			if candidate >= 1.0 && candidate < f64(max_int) {
				return int(candidate)
			}
			continue
		}
		if v >= q {
			return 1
		}
		return 2
	}
	return error('logseries: rejection sampler did not converge')
}

fn geometric_sample(probability f64, uniform_value f64) int {
	if probability == 1 {
		return 1
	}
	return int(math.floor(math.log(1 - uniform_value) / math.log(1 - probability))) + 1
}

// poisson returns integer event counts from VTL's global random stream.
pub fn poisson(lambda f64, shape []int, params TensorData) !&Tensor[int] {
	validate_poisson_rate(lambda)!
	mut result := zeros[int](shape, params)
	for i in 0 .. result.size {
		result.set_nth(i, sample_poisson_global(lambda)!)
	}
	return result
}

// hypergeometric returns the number of good items in draws made without
// replacement from a population containing ngood good and nbad bad items.
pub fn hypergeometric(ngood int, nbad int, nsample int, shape []int, params TensorData) !&Tensor[int] {
	validate_hypergeometric_parameters(ngood, nbad, nsample)!
	mut result := zeros[int](shape, params)
	log_factorials := hypergeometric_log_factorials_for_sample(ngood, nbad, nsample)
	hrua_config := hypergeometric_sampling_config(ngood, nbad, nsample, log_factorials)
	mut rng := rand.get_current_rng()
	for sample_index in 0 .. result.size {
		result.set_nth(sample_index, sample_hypergeometric_validated(ngood, nbad, nsample,
			hrua_config, mut rng)!)
	}
	return result
}

// multivariate_hypergeometric samples category counts from VTL's global RNG.
// The final output axis has one count per entry in colors.
pub fn multivariate_hypergeometric(colors &Tensor[int], nsample int, sample_shape []int, params TensorData) !&Tensor[int] {
	total_population := validate_multivariate_hypergeometric_inputs(colors, nsample, sample_shape)!
	mut output_shape := sample_shape.clone()
	output_shape << colors.size
	mut result := zeros[int](output_shape, params)
	if colors.size == 0 {
		return result
	}
	log_factorials := hypergeometric_log_factorial_table(total_population)
	mut rng := rand.get_current_rng()
	sample_count := result.size / colors.size
	for sample_index in 0 .. sample_count {
		mut remaining_population := total_population
		mut remaining_sample := nsample
		offset := sample_index * colors.size
		for category in 0 .. colors.size {
			category_count := colors.get_nth(category)
			if category == colors.size - 1 {
				result.set_nth(offset + category, remaining_sample)
			} else {
				hrua_config := hypergeometric_sampling_config(category_count,
					remaining_population - category_count, remaining_sample, log_factorials)
				selected := sample_hypergeometric_validated(category_count,
					remaining_population - category_count, remaining_sample, hrua_config,
					mut rng)!
				result.set_nth(offset + category, selected)
				remaining_population -= category_count
				remaining_sample -= selected
			}
		}
	}
	return result
}

fn validate_multivariate_hypergeometric_inputs(colors &Tensor[int], nsample int, sample_shape []int) !int {
	if colors.rank() != 1 {
		return error('multivariate_hypergeometric: colors must be a one-dimensional tensor')
	}
	mut total_population := 0
	for count in colors.to_array() {
		if count < 0 {
			return error('multivariate_hypergeometric: color counts must be non-negative')
		}
		if count > max_int - total_population {
			return error('multivariate_hypergeometric: total population exceeds the supported integer range')
		}
		total_population += count
	}
	if nsample < 0 || nsample > total_population {
		return error('multivariate_hypergeometric: sample size must be within the population')
	}
	mut sample_count := 1
	mut has_empty_dimension := false
	for dimension in sample_shape {
		if dimension < 0 {
			return error('multivariate_hypergeometric: sample dimensions must be non-negative')
		}
		if dimension == 0 {
			has_empty_dimension = true
			continue
		}
		if sample_count > max_int / dimension {
			return error('multivariate_hypergeometric: sample shape is too large')
		}
		sample_count *= dimension
	}
	if has_empty_dimension {
		sample_count = 0
	}
	if colors.size > 0 && sample_count > max_int / colors.size {
		return error('multivariate_hypergeometric: output shape is too large')
	}
	return total_population
}

fn hypergeometric_sampling_config(ngood int, nbad int, nsample int, log_factorials []f64) HypergeometricHruaConfig {
	total_population := ngood + nbad
	sample_count := if nsample < total_population - nsample {
		nsample
	} else {
		total_population - nsample
	}
	return if sample_count > 10 && ngood > 0 && nbad > 0 {
		hypergeometric_hrua_config(ngood, nbad, sample_count, log_factorials)
	} else {
		HypergeometricHruaConfig{}
	}
}

fn hypergeometric_log_factorials_for_sample(ngood int, nbad int, nsample int) []f64 {
	total_population := ngood + nbad
	sample_count := if nsample < total_population - nsample {
		nsample
	} else {
		total_population - nsample
	}
	if sample_count > 10 && ngood > 0 && nbad > 0 {
		return hypergeometric_log_factorial_table(if ngood > nbad { ngood } else { nbad })
	}
	return []f64{}
}

fn hypergeometric_log_factorial_table(max_value int) []f64 {
	if max_value > 100_000 {
		return []f64{}
	}
	mut values := []f64{len: max_value + 2}
	for i in 2 .. values.len {
		values[i] = values[i - 1] + math.log(f64(i))
	}
	return values
}

fn sample_hypergeometric_validated(ngood int, nbad int, nsample int, hrua_config HypergeometricHruaConfig, mut rng &rand.PRNG) !int {
	total_population := ngood + nbad
	sample_count := if nsample < total_population - nsample {
		nsample
	} else {
		total_population - nsample
	}
	mut selected_good := 0
	if sample_count > 10 && ngood > 0 && nbad > 0 {
		for {
			x := open_unit_interval(rng.f64_in_range(0.0, 1.0)!)
			y := rng.f64_in_range(0.0, 1.0)!
			candidate, accepted := hypergeometric_hrua_candidate(hrua_config, sample_count, x,
				y)
			if accepted {
				selected_good = candidate
				break
			}
		}
	} else {
		mut remaining_good := f64(if ngood < nbad { ngood } else { nbad })
		mut remaining := sample_count
		d1 := total_population - sample_count
		for remaining_good > 0 && remaining > 0 {
			u := rng.f64_in_range(0.0, 1.0)!
			remaining_good = hypergeometric_hyp_update(remaining_good, d1, remaining, u)
			remaining--
		}
		selected_good = int(f64(if ngood < nbad { ngood } else { nbad }) - remaining_good)
		if ngood > nbad {
			selected_good = sample_count - selected_good
		}
	}
	return if sample_count == nsample { selected_good } else { ngood - selected_good }
}

fn hypergeometric_hyp_update(remaining_good f64, d1 int, remaining_sample int, uniform_value f64) f64 {
	return remaining_good - math.floor(uniform_value + remaining_good / f64(d1 + remaining_sample))
}

// HypergeometricHruaConfig caches constants for the HRUA rejection sampler
// used by NumPy for larger samples; smaller samples use the inversion path.
// Reference implementation: https://github.com/numpy/numpy/blob/main/numpy/random/src/legacy/legacy-distributions.c
struct HypergeometricHruaConfig {
	good_larger    bool
	min_good       int
	max_good       int
	d6             f64
	d8             f64
	d10            f64
	d11            f64
	log_factorials []f64
}

fn hypergeometric_hrua_config(good int, bad int, sample int, log_factorials []f64) HypergeometricHruaConfig {
	population := good + bad
	min_good := if good < bad { good } else { bad }
	max_good := if good > bad { good } else { bad }
	m := if sample < population - sample { sample } else { population - sample }
	d4 := f64(min_good) / f64(population)
	d5 := 1.0 - d4
	d6 := f64(m) * d4 + 0.5
	d7 := math.sqrt(f64(population - m) * f64(sample) * d4 * d5 / f64(population - 1) + 0.5)
	d8 := 1.7155277699214135 * d7 + 0.8989161620588988
	d9 := int(math.floor(f64(m + 1) * f64(min_good + 1) / (f64(population) + 2)))
	d10 := hypergeometric_log_factorial(d9, log_factorials) + hypergeometric_log_factorial(min_good - d9,
		log_factorials) + hypergeometric_log_factorial(m - d9, log_factorials) + hypergeometric_log_factorial(max_good - m + d9,
		log_factorials)
	d11 := math.min(f64(if m < min_good { m } else { min_good }) + 1, math.floor(d6 + 16 * d7))
	return HypergeometricHruaConfig{
		good_larger:    good > bad
		min_good:       min_good
		max_good:       max_good
		d6:             d6
		d8:             d8
		d10:            d10
		d11:            d11
		log_factorials: log_factorials
	}
}

fn hypergeometric_hrua_candidate(hrua_config HypergeometricHruaConfig, sample int, x f64, y f64) (int, bool) {
	w := hrua_config.d6 + hrua_config.d8 * (y - 0.5) / x
	if w < 0 || w >= hrua_config.d11 {
		return 0, false
	}
	z := int(math.floor(w))
	t := hrua_config.d10 - (hypergeometric_log_factorial(z, hrua_config.log_factorials) + hypergeometric_log_factorial(hrua_config.min_good - z,
		hrua_config.log_factorials) + hypergeometric_log_factorial(sample - z,
		hrua_config.log_factorials) + hypergeometric_log_factorial(hrua_config.max_good - sample + z,
		hrua_config.log_factorials))
	if x * (4.0 - x) - 3.0 <= t {
		return if hrua_config.good_larger { sample - z } else { z }, true
	}
	if x * (x - t) >= 1 || 2 * math.log(x) > t {
		return 0, false
	}
	return if hrua_config.good_larger { sample - z } else { z }, true
}

fn hypergeometric_log_factorial(value int, log_factorials []f64) f64 {
	if value >= 0 && value < log_factorials.len {
		return log_factorials[value]
	}
	return math.log_gamma(f64(value + 1))
}

fn validate_hypergeometric_parameters(ngood int, nbad int, nsample int) ! {
	if ngood < 0 || nbad < 0 || nsample < 0 {
		return error('hypergeometric: population counts and sample size must be non-negative')
	}
	if nbad > max_int - ngood {
		return error('hypergeometric: total population size exceeds the supported integer range')
	}
	if nsample > ngood + nbad {
		return error('hypergeometric: sample size cannot exceed the population size')
	}
}

// weibull returns samples from the unit-scale Weibull distribution using
// VTL's global random stream.
pub fn weibull(shape_parameter f64, shape []int, params TensorData) !&Tensor[f64] {
	if shape_parameter <= 0 || math.is_nan(shape_parameter) || math.is_inf(shape_parameter, 0) {
		return error('weibull: shape parameter must be finite and positive')
	}
	mut result := zeros[f64](shape, params)
	for i in 0 .. result.size {
		u := rand.f64_in_range(0.0, 1.0)!
		result.set_nth(i, math.pow(-math.log(1.0 - u), 1.0 / shape_parameter))
	}
	return result
}

// gamma returns samples from a Gamma distribution on VTL's global random
// stream. `alpha` is the shape and `scale` is the scale parameter.
pub fn gamma(alpha f64, scale f64, shape []int, params TensorData) !&Tensor[f64] {
	validate_gamma_parameters(alpha, scale)!
	mut result := zeros[f64](shape, params)
	for i in 0 .. result.size {
		result.set_nth(i, sample_gamma_global(alpha, scale)!)
	}
	return result
}

// beta returns samples from the Beta distribution using VTL's global stream.
pub fn beta(alpha f64, beta f64, shape []int, params TensorData) !&Tensor[f64] {
	validate_gamma_parameters(alpha, 1)!
	validate_gamma_parameters(beta, 1)!
	mut result := zeros[f64](shape, params)
	for i in 0 .. result.size {
		x := sample_gamma_global(alpha, 1)!
		y := sample_gamma_global(beta, 1)!
		if x + y == 0 {
			return error('beta: sampled gamma values underflowed to zero')
		}
		result.set_nth(i, x / (x + y))
	}
	return result
}

// lognormal returns samples whose natural logarithm follows a normal
// distribution using VTL's global random stream.
pub fn lognormal(mean f64, sigma f64, shape []int, params TensorData) !&Tensor[f64] {
	if math.is_nan(mean) || math.is_inf(mean, 0) || sigma < 0 || math.is_nan(sigma)
		|| math.is_inf(sigma, 0) {
		return error('lognormal: mean must be finite and sigma must be finite and non-negative')
	}
	mut result := zeros[f64](shape, params)
	for i in 0 .. result.size {
		log_value := if sigma == 0 {
			mean
		} else {
			rand.normal(config.NormalConfigStruct{
				mu:    mean
				sigma: sigma
			})!
		}
		result.set_nth(i, math.exp(log_value))
	}
	return result
}

// dirichlet returns normalized Gamma samples. The final output axis contains
// categories and sample_shape defines the preceding axes.
pub fn dirichlet[T](alpha &Tensor[T], sample_shape []int, params TensorData) !&Tensor[f64] {
	if alpha.rank() != 1 || alpha.size == 0 {
		return error('dirichlet: concentration parameters must be a non-empty vector')
	}
	for dimension in sample_shape {
		if dimension < 0 {
			return error('dirichlet: sample dimensions must be non-negative')
		}
	}
	mut concentrations := []f64{len: alpha.size}
	for i in 0 .. alpha.size {
		value := td(alpha.get_nth(i)).f64()
		if value <= 0 || math.is_nan(value) || math.is_inf(value, 0) {
			return error('dirichlet: concentration parameters must be finite and positive')
		}
		concentrations[i] = value
	}
	mut output_shape := sample_shape.clone()
	output_shape << alpha.size
	sample_count := size_from_shape(sample_shape)
	mut result := zeros[f64](output_shape, params)
	for sample in 0 .. sample_count {
		start := sample * alpha.size
		mut total := 0.0
		for category, concentration in concentrations {
			value := sample_gamma_global(concentration, 1.0)!
			result.set_nth(start + category, value)
			total += value
		}
		if total == 0 || math.is_inf(total, 0) {
			return error('dirichlet: sampled gamma values could not be normalized')
		}
		for category in 0 .. alpha.size {
			index := start + category
			result.set_nth(index, result.get_nth(index) / total)
		}
	}
	return result
}

// chi_square returns samples from a chi-square distribution using VTL's
// global random stream.
pub fn chi_square(degrees_of_freedom f64, shape []int, params TensorData) !&Tensor[f64] {
	validate_degrees_of_freedom(degrees_of_freedom, 'chi_square')!
	mut result := zeros[f64](shape, params)
	for i in 0 .. result.size {
		result.set_nth(i, sample_gamma_global(degrees_of_freedom / 2, 2)!)
	}
	return result
}

// noncentral_chi_square returns samples from a noncentral chi-square
// distribution using VTL's global random stream.
pub fn noncentral_chi_square(degrees_of_freedom f64, noncentrality f64, shape []int, params TensorData) !&Tensor[f64] {
	validate_noncentral_distribution_parameters(degrees_of_freedom, noncentrality,
		'noncentral_chi_square')!
	mut result := zeros[f64](shape, params)
	mut rng := rand.get_current_rng()
	for i in 0 .. result.size {
		result.set_nth(i, sample_noncentral_chi_square(degrees_of_freedom, noncentrality,
			mut rng)!)
	}
	return result
}

// student_t returns samples from the standard Student's t distribution using
// VTL's global random stream.
pub fn student_t(degrees_of_freedom f64, shape []int, params TensorData) !&Tensor[f64] {
	validate_degrees_of_freedom(degrees_of_freedom, 'student_t')!
	mut result := zeros[f64](shape, params)
	for i in 0 .. result.size {
		normal_sample := rand.normal(config.NormalConfigStruct{})!
		chi_square_sample := sample_gamma_global(degrees_of_freedom / 2, 2)!
		if chi_square_sample <= 0 {
			return error('student_t: sampled chi-square value underflowed to zero')
		}
		result.set_nth(i, normal_sample / math.sqrt(chi_square_sample / degrees_of_freedom))
	}
	return result
}

// f_distribution returns samples from the F distribution using VTL's global
// random stream.
pub fn f_distribution(numerator_df f64, denominator_df f64, shape []int, params TensorData) !&Tensor[f64] {
	validate_degrees_of_freedom(numerator_df, 'f_distribution')!
	validate_degrees_of_freedom(denominator_df, 'f_distribution')!
	mut result := zeros[f64](shape, params)
	for i in 0 .. result.size {
		numerator := sample_gamma_global(numerator_df / 2, 2)!
		denominator := sample_gamma_global(denominator_df / 2, 2)!
		if denominator <= 0 {
			return error('f_distribution: sampled denominator underflowed to zero')
		}
		result.set_nth(i, (numerator / numerator_df) / (denominator / denominator_df))
	}
	return result
}

// noncentral_f returns samples from a noncentral F distribution using VTL's
// global random stream.
pub fn noncentral_f(numerator_df f64, denominator_df f64, noncentrality f64, shape []int, params TensorData) !&Tensor[f64] {
	validate_degrees_of_freedom(denominator_df, 'noncentral_f')!
	validate_noncentral_distribution_parameters(numerator_df, noncentrality, 'noncentral_f')!
	mut result := zeros[f64](shape, params)
	mut rng := rand.get_current_rng()
	for i in 0 .. result.size {
		numerator := sample_noncentral_chi_square(numerator_df, noncentrality, mut rng)!
		denominator := sample_gamma(denominator_df / 2, 2, mut rng)!
		if denominator <= 0 {
			return error('noncentral_f: sampled denominator underflowed to zero')
		}
		result.set_nth(i, (numerator / numerator_df) / (denominator / denominator_df))
	}
	return result
}

fn sample_gamma_global(alpha f64, scale f64) !f64 {
	shape := if alpha < 1 { alpha + 1 } else { alpha }
	d := shape - 1.0 / 3.0
	c := 1.0 / math.sqrt(9 * d)
	for _ in 0 .. 10000 {
		x := rand.normal(config.NormalConfigStruct{})!
		if 1 + c * x <= 0 {
			continue
		}
		u := rand.f64_in_range(0.0, 1.0)!
		mut sample, accepted := gamma_candidate(d, c, x, u)
		if accepted {
			if alpha < 1 {
				sample *= math.pow(rand.f64_in_range(0.0, 1.0)!, 1 / alpha)
			}
			return sample * scale
		}
	}
	return error('gamma: rejection sampler did not converge')
}

fn validate_poisson_rate(lambda f64) ! {
	if lambda < 0 || math.is_nan(lambda) || math.is_inf(lambda, 0) || lambda >= f64(max_int) {
		return error('poisson: lambda must be finite, non-negative, and fit in an int')
	}
}

fn sample_poisson_global(lambda f64) !int {
	if lambda == 0 {
		return 0
	}
	if lambda < 10 {
		limit := math.exp(-lambda)
		mut product := 1.0
		mut count := 0
		for product > limit {
			count++
			product *= rand.f64_in_range(0.0, 1.0)!
		}
		return count - 1
	}
	ptrs := poisson_ptrs_config(lambda)
	for _ in 0 .. 10000 {
		u := rand.f64_in_range(0.0, 1.0)!
		v := rand.f64_in_range(0.0, 1.0)!
		candidate, accepted := sample_poisson_ptrs_candidate(ptrs, u, v)
		if accepted {
			return candidate
		}
	}
	return error('poisson: rejection sampler did not converge')
}

struct PoissonPtrsConfig {
	lambda           f64
	a                f64
	b                f64
	inverse_alpha    f64
	quick_acceptance f64
}

fn poisson_ptrs_config(lambda f64) PoissonPtrsConfig {
	sqrt_lambda := math.sqrt(lambda)
	b := 0.931 + 2.53 * sqrt_lambda
	a := -0.059 + 0.02483 * b
	return PoissonPtrsConfig{
		lambda:           lambda
		a:                a
		b:                b
		inverse_alpha:    1.1239 + 1.1328 / (b - 3.4)
		quick_acceptance: 0.9277 - 3.6224 / (b - 2)
	}
}

fn sample_poisson_ptrs_candidate(ptrs PoissonPtrsConfig, uniform_value f64, threshold f64) (int, bool) {
	u := uniform_value - 0.5
	window := 0.5 - math.abs(u)
	candidate := math.floor((2 * ptrs.a / window + ptrs.b) * u + ptrs.lambda + 0.43)
	if candidate < 0 || candidate >= f64(max_int) {
		return 0, false
	}
	if window >= 0.07 && threshold <= ptrs.quick_acceptance {
		return int(candidate), true
	}
	if window < 0.013 && threshold > window {
		return 0, false
	}
	left := math.log(threshold * ptrs.inverse_alpha / (ptrs.a / (window * window) + ptrs.b))
	right := -ptrs.lambda + candidate * math.log(ptrs.lambda) - math.log_factorial(candidate)
	return int(candidate), left <= right
}

// NormalTensorData is the data for a normal distribution.

// NormalTensorData defines a public data structure for this module.

// NormalTensorData defines a public data structure for this module.
@[params]
pub struct NormalTensorData {
	TensorData
	config.NormalConfigStruct
}

// normal returns a tensor of normal random variables.
pub fn normal[T](shape []int, params NormalTensorData) &Tensor[T] {
	mut t := zeros[T](shape, memory: params.memory)
	mut iter := t.iterator()
	for {
		_, i := iter.next() or { break }
		rand_value := cast[T](rand.normal(mu: params.mu, sigma: params.sigma) or { math.nan() })
		t.set(i, rand_value)
	}
	return t
}

// random returns a new Tensor of given shape and type, initialized
// with random numbers between a given min and max value
pub fn random[T](min T, max T, shape []int, params TensorData) &Tensor[T] {
	mut t := zeros[T](shape, params)
	mut iter := t.iterator()
	for {
		_, i := iter.next() or { break }
		rand_value := random_in_range[T](min, max)
		t.set(i, rand_value)
	}
	return t
}

// random_seed resets VTL's global random generator for reproducible results.
// The seed affects random tensor constructors and model parameter
// initialization that use V's default random generator.
pub fn random_seed(i int) {
	rand.seed([u32(i), 0])
}

fn random_in_range[T](min T, max T) T {
	$if T is u16 {
		return u16(rand.int_in_range(int(min), int(max)) or { u16(min) })
	}
	$if T is u8 {
		return u8(rand.int_in_range(int(min), int(max)) or { int(min) })
	}
	$if T is u32 {
		return rand.u32_in_range(min, max) or { min }
	}
	$if T is u64 {
		return rand.u64_in_range(min, max) or { min }
	}
	$if T is i8 {
		return i8(rand.int_in_range(int(min), int(max)) or { i8(min) })
	}
	$if T is i16 {
		return i16(rand.int_in_range(int(min), int(max)) or { int(min) })
	}
	$if T is i32 {
		return i32(rand.int_in_range(int(min), int(max)) or { int(min) })
	}
	$if T is int {
		return rand.int_in_range(min, max) or { min }
	}
	$if T is i64 {
		return rand.i64_in_range(min, max) or { min }
	}
	$if T is f32 {
		return rand.f32_in_range(min, max) or { min }
	}
	$if T is f64 {
		return rand.f64_in_range(min, max) or { min }
	}
	return min
}
