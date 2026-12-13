import unittest
import numpy as np
from common import initial_temperature, exact_temperature, time_settings
import original
import optimized


class HeatTests(unittest.TestCase):
    def test_solvers_agree(self):
        for case in ('heating', 'exact'):
            u = initial_temperature(12, case)
            for steps in (0, 1, 2, 21):
                np.testing.assert_allclose(original.solve(u, .2, steps), optimized.solve(u, .2, steps), atol=1e-14, rtol=1e-12)

    def test_fixed_boundary_and_input(self):
        u = initial_temperature(12)
        before = u.copy()
        for solver in (original.solve, optimized.solve):
            v = solver(u, .2, 20)
            np.testing.assert_array_equal(v[[0, -1], :], before[[0, -1], :])
            np.testing.assert_array_equal(v[:, [0, -1]], before[:, [0, -1]])
            np.testing.assert_array_equal(u, before)
            self.assertTrue(np.all((0 <= v) & (v <= 1)))

    def test_convergence(self):
        errors = []
        for n in (20, 40, 80):
            steps, dt, r = time_settings(n, .02)
            self.assertAlmostEqual(steps*dt, .02)
            self.assertLessEqual(r, .25)
            errors.append(np.sqrt(np.mean((optimized.solve(initial_temperature(n, 'exact'), r, steps)-exact_temperature(n, .02))**2)))
        self.assertTrue(all(3.5 < a/b < 4.5 for a,b in zip(errors, errors[1:])))

    def test_unstable_step_rejected(self):
        for solver in (original.solve, optimized.solve):
            with self.assertRaises(ValueError):
                solver(initial_temperature(10), .26, 1)


if __name__ == '__main__':
    unittest.main()
