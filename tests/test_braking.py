import unittest
from app.braking import braking_displacement


class TestBrakingDisplacement(unittest.TestCase):
    def test_before_stopping(self):
        self.assertAlmostEqual(braking_displacement(10, 2, 2), 16)

    def test_at_stopping_time(self):
        self.assertAlmostEqual(braking_displacement(10, 2, 5), 25)

    def test_after_stopping(self):
        self.assertAlmostEqual(braking_displacement(10, 2, 8), 25)

    def test_zero_deceleration(self):
        self.assertAlmostEqual(braking_displacement(10, 0, 3), 30)

    def test_stationary_vehicle(self):
        self.assertAlmostEqual(braking_displacement(0, 2, 5), 0)

    def test_negative_inputs(self):
        for values in [(-1, 2, 1), (1, -2, 1), (1, 2, -1)]:
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    braking_displacement(*values)


if __name__ == "__main__":
    unittest.main()