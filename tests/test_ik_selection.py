from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"vr"))
from robodojo_vr.ik_selection import choose_solution
from robodojo_vr.mapping import ClutchMapping, angle


class IKSelectionTests(unittest.TestCase):
    def test_guard_eligible_candidate_wins_before_weighted_posture_cost(self):
        candidates=np.zeros((2,6));candidates[0,3]=.7;candidates[1,:2]=.4
        limits=(np.full(6,-3),np.full(6,3))
        # The cheaper wrist change exceeds the per-joint branch guard.
        np.testing.assert_allclose(choose_solution(candidates,[True,True],np.zeros(6),limits,np.zeros(6)),candidates[0])
        np.testing.assert_allclose(choose_solution(candidates,[True,True],np.zeros(6),limits,np.zeros(6),max_jump=.6),candidates[1])

    def test_scaled_rotation_remains_continuous_across_half_turn(self):
        m=ClutchMapping(dict(vr_to_env_quaternion_wxyz=[1,0,0,0],link6_to_tcp=[0,0,0,1,0,0,0],
                            translation_scale=1,rotation_scale=.55,clutch_press=.75,clutch_release=.25))
        hand=dict(valid=True,grip=0,pose=[0,0,0,1,0,0,0]);link=[0,0,0,1,0,0,0]
        m.update(hand,link);hand['grip']=1;previous,_=m.update(hand,link)
        for degrees in range(10,361,10):
            radians=np.deg2rad(degrees)
            hand['pose'][3:]=[np.cos(radians/2),0,0,np.sin(radians/2)]
            value,_=m.update(hand,link)
            self.assertAlmostEqual(angle(previous[3:],value[3:]),np.deg2rad(5.5))
            previous=value
    def test_nearby_solution_wins_over_first_seed_and_invalid_flags(self):
        values=np.array([[2.8]*6,[.1]*6,[0]*6,[np.nan]*6])
        selected=choose_solution(values,[True,True,False,True],np.zeros(6),
                                 (np.full(6,-3),np.full(6,3)),np.zeros(6))
        np.testing.assert_allclose(selected,np.full(6,.1))

    def test_equivalent_angle_stays_near_reference_inside_limits(self):
        value=np.zeros((1,6));value[0,5]=-.15
        reference=np.zeros(6);reference[5]=6.1
        selected=choose_solution(value,[True],reference,(np.full(6,-2*np.pi),np.full(6,2*np.pi)),np.zeros(6))
        self.assertAlmostEqual(selected[5],2*np.pi-.15)
        self.assertLess(abs(selected[5]-reference[5]),.05)

    def test_no_feasible_candidate_returns_none(self):
        self.assertIsNone(choose_solution(np.full((2,6),2),[True,False],np.zeros(6),
                                         (np.full(6,-1),np.full(6,1)),np.zeros(6)))

    def test_rotation_gain_and_rebase_do_not_need_grip_release(self):
        m=ClutchMapping(dict(vr_to_env_quaternion_wxyz=[1,0,0,0],link6_to_tcp=[0,0,0,1,0,0,0],
                            translation_scale=1,rotation_scale=.5,clutch_press=.75,clutch_release=.25))
        hand=dict(valid=True,grip=0,pose=[0,0,0,1,0,0,0])
        link=[0,0,0,1,0,0,0];m.update(hand,link)
        hand['grip']=1;anchor,_=m.update(hand,link)
        hand['pose'][3:]=[np.sqrt(.5),0,0,np.sqrt(.5)]
        rotated,_=m.update(hand,link)
        self.assertAlmostEqual(angle(anchor[3:],rotated[3:]),np.pi/4)
        hand['pose'][0]=.5;m.rebase(hand,[.05,0,0,1,0,0,0])
        hand['pose'][0]-=.02
        recovered,status=m.update(hand,link)
        self.assertEqual(status,'engaged');self.assertAlmostEqual(recovered[0],.03)


if __name__=='__main__':unittest.main()
