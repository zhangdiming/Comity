import unittest
from audit_r30 import telemetry, exact_less
from recheck_r30 import check_candidate


class VerificationTests(unittest.TestCase):
    def candidate(self, misses, fixed="w3", low="w1"):
        calls = []

        def observe(cfg, rate):
            calls.append((cfg, rate))
            return misses[len(calls)-1]

        outcome = check_candidate(fixed, {.8:"w3", .6:low}, 780,
                                  lambda x: .6 if x <= .6 * 1020 * 1.1 else .8,
                                  observe, .005)
        return calls, outcome

    def test_equal_config_does_not_skip_recheck(self):
        calls, result = self.candidate([0., .005])
        self.assertEqual(calls, [("w3", 780), ("w1", 663)])
        self.assertFalse(result["passed"])
        self.assertTrue(self.candidate([0., .0049])[1]["passed"])

    def test_no_change_and_distinct_config(self):
        self.assertEqual(self.candidate([.0], low="w3")[0], [("w3", 780)])
        calls, result = self.candidate([.0, .006, .0], fixed="other")
        self.assertEqual(calls, [("other",780), ("w3",780), ("w1",663)])
        self.assertFalse(result["passed"])

    def test_telemetry(self):
        sample = dict(throttle=0, clk_cap=1)
        self.assertEqual(telemetry([sample, dict(throttle=1, clk_cap=0)]),
                         dict(samples=2, throttle=1, clk_cap=1))
        for bad in ([], [dict(throttled=0, clock_cap=0)], [dict(sample, throttle=None)]):
            with self.assertRaises(ValueError):
                telemetry(bad)

    def test_signed_ranks(self):
        self.assertEqual(exact_less([0, 0] + [-1]*7), 1/128)
        self.assertEqual(exact_less([0, 0]), 1.)
        self.assertEqual(exact_less([-1, 1, 0]), .75)
        self.assertEqual(exact_less([-1]*27), 1/2**27)


        self.assertEqual(exact_less([0, -1, -2, 3]), .5)
        self.assertEqual(exact_less([0, -1, -2, 3], pratt=False), .625)


if __name__ == "__main__":
    unittest.main()
