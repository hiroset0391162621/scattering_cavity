import unittest

import numpy as np

import validation.envelope_data as data
from crackscatter import (CrackSystem, Dry, Family, Fluid, FluidFilled, KawaharaYamashita, LineMoment, PlaneWave,
                          random_cracks)
from crackscatter.population import segment_gap
from validation import one_stage
from validation.dense_media import UNIT

GAS = data.FILLINGS['gas']
WAVES = [PlaneWave('P', 20), PlaneWave('S', -35)]


def cracks_of(filling, seed=3):
    """validation.envelope_data と同じ長さと密度の，小さい並び（25 本）．"""
    return random_cracks(Family(data.DENSITY * np.pi / 4, data.LENGTH, filling), (-9, 9, -9, 9), seed)


class GasCracksTest(unittest.TestCase):
    """ガス入り（開口にばねが働く）のクラックの群を境界積分法で解くときの確認．中身は validation.envelope_data の 'gas'．"""

    def test_filling_is_the_gas_of_the_one_stage_model(self):
        """包絡線のモデルで仮定するガス入りのクラックと同じ中身で，ばねの強さを表す数 C は 1．"""
        self.assertEqual(GAS, one_stage.FILLINGS['gas'])
        self.assertAlmostEqual(GAS.stiffness_number(UNIT, data.LENGTH), 1.0, places=12)
        self.assertAlmostEqual(GAS.fluid.bulk_modulus / GAS.thickness(data.LENGTH / 2), 0.5, places=12)    # 剛性率 ÷ 半長 が単位

    def test_layout_does_not_depend_on_the_filling(self):
        """同じ番号の配置では，クラックの位置と向きが，空のクラックと同じ．"""
        for seed in data.SEEDS[:2]:
            dry, gas = data.layout('dry', seed), data.layout('gas', seed)
            for name in ('x', 'z', 'angle', 'half_length'):
                np.testing.assert_array_equal(getattr(dry, name), getattr(gas, name))

    def test_energy_balance(self):
        """吸収のない中身なので，遠くへ出ていく散乱波のエネルギーが，入射波から失われたエネルギーに等しい．"""
        for omega in (1.0, 2.0, 4.0):
            field = CrackSystem(UNIT, cracks_of(GAS), omega=omega).solve(WAVES)
            for source in (0, 1):
                e = field.cross_sections(source)
                self.assertAlmostEqual(e['scattered'] / e['removed'], 1.0, delta=1e-5)
                self.assertLess(abs(e['absorbed'] / e['removed']), 1e-12)

    def test_faces_feel_a_spring(self):
        """クラック面の近くの波動場から求め直した法線応力が，ばねの強さ × 開口に等しく，せん断応力は 0．"""
        cracks = cracks_of(GAS)
        system = CrackSystem(UNIT, cracks, omega=1.0, extra_basis=25)       # 面の 1 点の応力は収束が遅い
        source = LineMoment(-12.0, -9.5)
        field = system.solve(source)
        checked = 0
        for i in range(len(cracks)):
            a, (tx, tz) = cracks.half_length[i], cracks.tangent[:, i]
            nx, nz = -tz, tx
            t0 = 0.2
            x, z = cracks.x[i] + t0 * a * tx, cracks.z[i] + t0 * a * tz
            everyone = cracks.x, cracks.z, *cracks.tangent, cracks.half_length
            others = [v[np.arange(len(cracks)) != i] for v in everyone]
            if segment_gap((x, z, nx, nz, 0.12 * a), others).min() < 0.1 * a:
                continue
            d, s = 0.03 * a, 0.01 * a
            at = lambda p, q: field.total(x + p * tx + q * nx, z + p * tz + q * nz)[0, :, 0]
            side = [3 * at(0, e * s) - 3 * at(0, 2 * e * s) + at(0, 3 * e * s) for e in (1, -1)]
            jump = side[0] - side[1]
            opening, slip = field.jump(i, [t0])
            np.testing.assert_allclose([jump @ [nx, nz], jump @ [tx, tz]], [opening[0], slip[0]],
                                       atol=0.01 * max(abs(opening[0]), abs(slip[0])))

            def traction(q):
                along = (at(s, q) - at(-s, q)) / (2 * s)
                across = (at(0, q + s) - at(0, q - s)) / (2 * s)
                n, v = np.array([nx, nz]), np.array([tx, tz])
                lam = system.medium.lam
                return np.array([(lam + 2) * across @ n + lam * along @ v, across @ v + along @ n])

            face = 3 * traction(d) - 3 * traction(2 * d) + traction(3 * d)
            scale = np.abs(source.traction(system.medium, np.array([x]), np.array([z]), nx, nz, nx, nz)).max()
            spring = GAS.fluid.bulk_modulus / GAS.thickness(a) * opening[0]
            self.assertGreater(abs(spring), 0.03 * scale)                   # ばねの応力は，小さくない
            self.assertLess(abs(face[0] - spring), 0.01 * scale)
            self.assertLess(abs(face[1]), 0.01 * scale)
            checked += 1
            if checked == 3:
                break
        self.assertEqual(checked, 3)

    def test_soft_and_stiff_springs_are_dry_and_liquid_filled_cracks(self):
        """ばねをごくやわらかくすると空のクラック，ごく硬くすると液体入りのクラックの解になる．"""
        limits = ((FluidFilled(Fluid(1e-9, 1e-3), aspect=1.0, flow=False), Dry()),
                  (FluidFilled(Fluid(1e9, 1e-3), aspect=1.0, flow=False), KawaharaYamashita()))
        for spring, limit in limits:
            found, known = (CrackSystem(UNIT, cracks_of(filling), omega=2.0).solve(WAVES).scattered([-15.0, 20.0], [12.0, 3.0])
                            for filling in (spring, limit))
            np.testing.assert_allclose(found, known, atol=1e-6 * np.abs(known).max())


if __name__ == '__main__':
    unittest.main()
