import unittest
import numpy as np
import anatomy as A
from direct_frame_pose import balance_trunk_and_legs


class PelvisProportionTests(unittest.TestCase):
    def setUp(self):
        self.marks = {str(j): [x, y, "contour"] for j, x, y in
                      [(0, 40, 80), (9, 40, 20), (1, 35, 80), (2, 35, 120), (3, 35, 160)]}

    def test_estimated_share_preserves_calibrated_legs_and_shoe_size(self):
        scaled = balance_trunk_and_legs(A.REST, [{"actors": {"0": self.marks}}] * 10, 0)
        height = scaled[9, 2] - scaled[3, 2]
        np.testing.assert_array_equal(scaled[[1, 2, 3, 4, 5, 6]], A.REST[[1, 2, 3, 4, 5, 6]])
        self.assertAlmostEqual((scaled[0, 2] - scaled[3, 2]) / height, 80 / 140)
        np.testing.assert_allclose(scaled[list(A.FEET[1])] - scaled[3],
                                   A.REST[list(A.FEET[1])] - A.REST[3])

    def test_crouch_or_machine_anchors_do_not_calibrate_the_rig(self):
        crouch = self.marks | {"2": [80, 90, "visible"]}
        rows = [{"actors": {"0": crouch}}, {"actors": {"0": self.marks},
                "machine_proposals": {"0":[3]}}] * 10
        np.testing.assert_array_equal(balance_trunk_and_legs(A.REST, rows, 0), A.REST)
