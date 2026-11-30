"""Tests for the benchmark matrix runner: parsers, validation, and capability gating."""

import argparse
import unittest

import run_matrix as rm


PAIR_TEXT = """vtl | device=cpu | dtype=float64 | backend=pure-V
source | op | size | median_ms | stddev_ms | checksum
vtl | sum | 100000 | 0.0100 | 0.0010 | 500500.0000
vtl | gemm | 128x128 | 0.2000 | 0.0100 | 307.382288
vtl | mlp_train_step | 32x128-64-64-32 | 1.2000 | 0.2000 | -0.666213
vtl | dataload_permuted | 16384x64 b256 | 22.0000 | 1.0000 | 62.898910
"""


def fake_args(**overrides):
    values = dict(v_command="v", build_dir="/nonexistent", threads=2, reps=2, warmup_runs=0,
                  run_timeout=5, reuse_binaries=False, cc="gcc", python="python3")
    values.update(overrides)
    return argparse.Namespace(**values)


class ParserTests(unittest.TestCase):
    def test_inline_parser_reads_checksum_on_next_line(self):
        text = "vtl maximum 1048576 f32 | 0.957 ms\nchecksum: 169131123\n"
        (case,) = rm.parse_inline("vtl")(text)
        self.assertEqual((case.operation, case.dtype, case.shape), ("maximum", "f32", (1048576,)))
        self.assertAlmostEqual(case.ms, 0.957)
        self.assertEqual(case.checksum, 169131123.0)

    def test_inline_parser_reads_same_line_checksum(self):
        text = "numpy cumsum 1048576 f64 | 2.866 ms | checksum 274515906518.400024\n"
        (case,) = rm.parse_inline("numpy")(text)
        self.assertAlmostEqual(case.checksum, 274515906518.400024)

    def test_pair_parser_keeps_op_and_size(self):
        cases = rm.parse_pair("vtl")(PAIR_TEXT)
        self.assertEqual([c.operation for c in cases],
                         ["sum", "gemm", "mlp_train_step", "dataload_permuted"])
        self.assertEqual(cases[2].shape, (32, 128))
        self.assertEqual(cases[0].stddev_ms, 0.001)

    def test_gemm_pair_matches_numpy_key(self):
        (vtl_case,) = [c for c in rm.gemm_from_pair(PAIR_TEXT)]
        (np_case,) = rm.gemm_numpy("numpy gemm 128x128 | 0.604 ms | 6.941 GFLOPS | 307.382288\n")
        self.assertEqual(vtl_case.key, np_case.key)

    def test_fft_parser_converts_microseconds(self):
        text = ("VTL real f64 rfft forward transform\nlayout,size,iterations,samples,median_us,"
                "min_us,max_us,max_abs_error,checksum\ncontiguous,256,100,7,1.540,1.0,3.5,"
                "2.4e-13,512.000000\nVTL real f32-input rfft\nlayout,size\n"
                "strided,256,100,7,2.000,1.0,3.5,2.7e-06,512.000001\n")
        (f64,) = rm.parse_fft("f64", 0)(text)
        (f32,) = rm.parse_fft("f32", 1)(text)
        self.assertAlmostEqual(f64.ms, 0.00154)
        self.assertEqual((f32.operation, f32.dtype), ("rfft_strided", "f32"))


class AggregationTests(unittest.TestCase):
    def test_median_and_spread_over_runs(self):
        runs = [[rm.Case("sum", "f64", (10,), ms, 1.0)] for ms in (3.0, 1.0, 2.0)]
        (entry,) = rm.aggregate(runs).values()
        stats = rm.stats_of(entry["ms"])
        self.assertEqual(stats["median_ms"], 2.0)
        self.assertEqual((stats["min_ms"], stats["max_ms"]), (1.0, 3.0))
        self.assertAlmostEqual(stats["rel_spread"], 1.0)

    def test_rejects_missing_case_and_bad_time(self):
        with self.assertRaises(ValueError):
            rm.aggregate([[rm.Case("a", "f64", (1,), 1.0, 1.0)], []])
        with self.assertRaises(ValueError):
            rm.aggregate([[rm.Case("a", "f64", (1,), 0.0, 1.0)]])


class GroupTests(unittest.TestCase):
    def make_runner(self, caps):
        return rm.Runner(fake_args(), caps)

    def seed(self, runner, key, spec_kind, outputs, status="ok", reason=""):
        spec = next(r for r in rm.RUNS if r.key == key)
        runner.results[key] = rm.RunResult(spec, status, reason, outputs)

    def group(self, benchmark, backend):
        return next(g for g in rm.GROUPS if g.benchmark == benchmark and g.backend == backend)

    def test_checksum_mismatch_fails_closed(self):
        runner = self.make_runner({"numpy": {"available": True}})
        self.seed(runner, "v_ptp", "v", ["vtl ptp 8 f64 | 1.0 ms\nchecksum: 2000\n"] * 2)
        self.seed(runner, "py_ptp", "py", ["numpy ptp 8 f64 | 2.0 ms\nchecksum: 2001\n"] * 2)
        record, skipped = rm.build_group(self.group("ptp", "pure-v"), runner)
        self.assertEqual(skipped, [])
        result = record["results"][0]
        self.assertEqual(result["correctness_status"], "fail")
        self.assertAlmostEqual(result["numpy_over_vtl"], 2.0)

    def test_missing_torch_keeps_vtl_side_and_records_skip(self):
        caps = {"numpy": {"available": True}, "torch": {"available": False, "reason": "no torch"}}
        runner = self.make_runner(caps)
        self.seed(runner, "v_pair_purev", "v", [PAIR_TEXT] * 2)
        record, skipped = rm.build_group(self.group("pytorch-pair", "pure-v"), runner)
        self.assertEqual(record["status"], "partial")
        self.assertEqual(len(record["results"]), 4)
        for result in record["results"]:
            self.assertEqual(result["baseline_status"], "skipped")
            self.assertNotIn("pytorch_median_ms", result)
        self.assertEqual(skipped[0]["status"], "skipped")
        self.assertEqual(skipped[0]["side"], "pytorch")
        self.assertIn("torch", skipped[0]["reason"])

    def test_unavailable_vtl_backend_is_skipped_not_faked(self):
        caps = {"numpy": {"available": True}, "lapacke": {"available": False, "reason": "none"}}
        runner = self.make_runner(caps)
        record, skipped = rm.build_group(self.group("reduced-svd", "lapacke"), runner)
        self.assertIsNone(record)
        self.assertEqual(skipped[0]["status"], "skipped")
        self.assertEqual(skipped[0]["side"], "vtl")

    def test_statistical_validation_for_distinct_rng_streams(self):
        runner = self.make_runner({"numpy": {"available": True}})
        vtl = "hypergeometric | 100000 samples (population) | 4.0 | 7 samples\nchecksum: 174648\n"
        base = "NumPy hypergeometric mean: 9.0 ms\nchecksum: 174692\n"
        self.seed(runner, "v_hypergeometric", "v", [vtl] * 2)
        self.seed(runner, "py_hypergeometric", "py", [base] * 2)
        record, _ = rm.build_group(self.group("hypergeometric", "pure-v"), runner)
        self.assertEqual(record["results"][0]["correctness_status"], "pass")
        self.assertEqual(record["results"][0]["checksum_validation"], "statistical")


class MarkdownTests(unittest.TestCase):
    def test_table_lists_skips(self):
        payload = {
            "schema_version": 3, "generated_utc": "x",
            "environment": {"os": "o", "machine": "m", "logical_cpu_count": 1, "v_version": "v",
                            "c_compiler": "gcc", "numpy_version": "2", "torch_version": None},
            "method": {"warmup_runs": 0, "reps": 1, "threads": 2},
            "benchmarks": [],
            "skipped": [{"benchmark": "b", "backend": "cuda", "side": "vtl", "status": "skipped",
                         "reason": "not wired | yet"}],
        }
        table = rm.markdown(payload)
        self.assertIn("PyTorch: not installed", table)
        self.assertIn("not wired / yet", table)


if __name__ == "__main__":
    unittest.main()
