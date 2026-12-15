import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vr"))
from robodojo_vr.screw_fit import (
    BOLT_SCALE,
    CONTACT_M,
    HOLE_M,
    SCORE_XY_M,
    SHAFT_M,
    apply_bolt_scale,
    fit_authored_screw,
    relax_screw_contact,
    screw_contact_offset,
)


class Attr:
    def __init__(self, value):
        self.value = value

    def IsValid(self):
        return True

    def Get(self):
        return self.value

    def Set(self, value):
        self.value = value


class Prim:
    def __init__(self, path, offset, children=()):
        self.path = path
        self.attr = Attr(offset) if offset is not None else None
        self.children = list(children)

    def GetPath(self):
        return self.path

    def GetAttribute(self, name):
        return self.attr

    def GetChildren(self):
        return self.children


class Stage:
    def __init__(self, prims):
        self.prims = prims

    def Traverse(self):
        return self.prims


class ScrewFitTests(unittest.TestCase):
    def test_the_bolt_is_scaled_once_so_the_shaft_fits_the_hole(self):
        applied = []

        class Bolt:
            category_name = "factory_bolt"
            scale = [1.0, 1.0, 1.0]

            def set_local_scale(self, scale):
                applied.append(list(scale))

        class Nut:
            category_name = "factory_nut"
            scale = [1.0, 1.0, 1.0]

        bolt, nut = Bolt(), Nut()
        self.assertTrue(apply_bolt_scale(bolt))
        self.assertEqual(bolt.scale, [0.86, 0.86, 0.86])
        self.assertEqual(applied, [[0.86, 0.86, 0.86]])
        self.assertFalse(apply_bolt_scale(bolt))
        self.assertEqual(bolt.scale, [0.86, 0.86, 0.86])
        self.assertFalse(apply_bolt_scale(nut))

    def test_a_ten_millimetre_contact_skin_on_the_screw_comes_in(self):
        self.assertEqual(screw_contact_offset("/World/factory_bolt_0/collision", 0.01), 0.0001)
        self.assertEqual(screw_contact_offset("/World/factory_nut_1/collision", 0.01), 0.0001)
        self.assertIsNone(screw_contact_offset("/World/factory_bolt_0/collision", 0.0001))
        self.assertIsNone(screw_contact_offset("/World/hammer/collision", 0.01))
        stage = Stage([
            Prim("/World/factory_bolt_0/collision/model", 0.01),
            Prim("/World/bowl/collision", 0.01),
        ])
        self.assertEqual(relax_screw_contact(stage), 1)
        self.assertEqual(stage.prims[0].attr.Get(), 0.0001)
        self.assertEqual(stage.prims[1].attr.Get(), 0.01)

    def test_the_authored_shapes_are_fit_before_physics_reads_them(self):
        child = Prim("/World/factory_bolt_0/collision/model", 0.01)
        bolt = Prim("/World/env_0/factory_bolt/factory_bolt_0", None, [child])
        scale = fit_authored_screw("factory_bolt", [1.0, 1.0, 1.0], bolt)
        self.assertEqual(scale, [0.86, 0.86, 0.86])
        self.assertEqual(child.attr.Get(), 0.0001)
        nut_child = Prim("/World/factory_nut_0/collision/collisions", 0.01)
        nut = Prim("/World/env_0/factory_nut/factory_nut_0", None, [nut_child])
        self.assertEqual(fit_authored_screw("factory_nut", [1.0, 1.0, 1.0], nut), [1.0, 1.0, 1.0])
        self.assertEqual(nut_child.attr.Get(), 0.0001)
        play = (HOLE_M - SHAFT_M * BOLT_SCALE) / 2
        self.assertGreater(play, 2 * CONTACT_M)
        self.assertLess(play, SCORE_XY_M)
        bowl = Prim("/World/bowl", 0.01)
        self.assertEqual(fit_authored_screw("bowl", [1.0, 1.0, 1.0], bowl), [1.0, 1.0, 1.0])
        self.assertEqual(bowl.attr.Get(), 0.01)


if __name__ == "__main__":
    unittest.main()
