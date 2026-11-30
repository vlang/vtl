module npy

fn test_parse_numeric_descriptors() ! {
	i4 := parse_descriptor_policy('<i4')!
	assert i4.family == .integer
	assert i4.width == 4
	assert i4.byte_order == `<`
	assert i4.is_numeric()

	assert parse_descriptor_policy('|b1')!.family == .boolean
	assert parse_descriptor_policy('>u2')!.family == .unsigned
	assert parse_descriptor_policy('<f8')!.family == .float
	assert parse_descriptor_policy('<c16')!.family == .complex
}

fn test_parse_non_numeric_descriptors() ! {
	bytes := parse_descriptor_policy('|S5')!
	assert bytes.family == .bytes
	assert bytes.width == 5
	assert !bytes.is_numeric()
	assert bytes.label() == 'fixed-width bytes'

	unicode := parse_descriptor_policy('<U3')!
	assert unicode.family == .unicode
	assert unicode.width == 3

	assert parse_descriptor_policy('<M8[ns]')!.family == .datetime
	assert parse_descriptor_policy('<m8[us]')!.unit == 'us'
	assert parse_descriptor_policy('|O')!.family == .object
	assert parse_descriptor_policy('|V4')!.family == .void
}

fn test_datetime_keeps_unit_and_requires_width_eight() ! {
	dt_desc := parse_descriptor_policy('<M8[ms]')!
	assert dt_desc.unit == 'ms'
	assert dt_desc.width == 8

	parse_descriptor_policy('<M4[ns]') or {
		assert err.msg().contains('width must be 8')
		return
	}
	assert false, 'datetime width other than 8 should be rejected'
}

fn test_ensure_supported_accepts_numeric_families() ! {
	for descriptor in ['|b1', '<i4', '>u8', '<f8', '<c16'] {
		parse_descriptor_policy(descriptor)!.ensure_supported()!
	}
}

fn test_ensure_supported_rejects_non_numeric_families() ! {
	cases := [
		['|S5', 'fixed-width bytes']
		['<U3', 'fixed-width unicode string']
		['<M8[ns]', 'datetime']
		['<m8[us]', 'timedelta']
		['|O', 'object']
		['|V4', 'structured/void'],
	]
	for case in cases {
		descriptor := parse_descriptor_policy(case[0])!
		descriptor.ensure_supported() or {
			assert err.msg().contains(case[1])
			assert err.msg().contains('companion table/array package')
			continue
		}
		assert false, '${case[0]} should be rejected'
	}
}

fn test_ensure_supported_rejects_unsupported_numeric_widths() ! {
	parse_descriptor_policy('<f2')!.ensure_supported() or {
		assert err.msg().contains('unsupported width')
		return
	}
	assert false, 'f2 has no VTL tensor type'
}

fn test_parse_rejects_malformed_descriptors() ! {
	parse_descriptor_policy('') or {
		assert err.msg().contains('empty descriptor')
		return
	}
	assert false, 'empty descriptor should be rejected'
}

fn test_parse_rejects_unknown_kind() ! {
	parse_descriptor_policy('|X4') or {
		assert err.msg().contains('unknown kind')
		return
	}
	assert false, 'unknown kind should be rejected'
}

fn test_parse_rejects_missing_datetime_unit() ! {
	parse_descriptor_policy('<M8') or {
		assert err.msg().contains('missing datetime unit')
		return
	}
	assert false, 'datetime without unit should be rejected'
}

fn test_parse_rejects_trailing_data_after_datetime_unit() ! {
	parse_descriptor_policy('<M8[ns]x') or {
		assert err.msg().contains('trailing data')
		return
	}
	assert false, 'trailing data after datetime unit should be rejected'
}

fn test_parse_rejects_pipe_byte_order_for_multibyte_numeric() ! {
	for descriptor in ['|i4', '|u2', '|f8', '|c16'] {
		parse_descriptor_policy(descriptor) or {
			assert err.msg().contains('invalid byte order')
			continue
		}
		assert false, '${descriptor} should be rejected'
	}
	// Single-byte pipe descriptors remain valid.
	parse_descriptor_policy('|i1')!.ensure_supported()!
	parse_descriptor_policy('|b1')!.ensure_supported()!
}

fn test_family_lists_are_disjoint() ! {
	supported := supported_families()
	excluded := excluded_families()
	assert supported.len == 5
	assert excluded.len == 6
	for family in supported {
		assert family !in excluded
	}
}
