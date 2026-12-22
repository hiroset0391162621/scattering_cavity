import contextlib
import csv
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from validation import disc_cluster as dc
from validation import disc_many as dm


class ClusterTest(unittest.TestCase):
    """クラック群の波形（validation/disc_cluster.py）：配置，周波数と波形の行き来，ランダム媒質，2 つの方法の一致．"""

    def test_layout(self):
        """クラックは決めた枚数だけ球の中にあり，互いに交わらず，隙間と震源からの距離が下限以上．"""
        centres, normals = dc.discs()
        axes = dm.frames(normals)
        self.assertEqual(len(centres), dc.COUNT)
        self.assertLessEqual(np.linalg.norm(centres, axis=1).max(), dc.SPHERE)
        for i in range(dc.COUNT):
            self.assertGreaterEqual(dm.to_disc(np.zeros((1, 3)), centres[i], axes[i, 2])[0], dc.CLEAR)
            others = [j for j in range(i + 1, dc.COUNT) if np.linalg.norm(centres[i] - centres[j]) < 2 + dc.GAP]
            if others:
                self.assertFalse(dm.intersects(centres[i], axes[i, 2], centres[others], axes[others, 2]).any())
                self.assertGreaterEqual(min(dm.gap(centres[i], axes[i], centres[j], axes[j]) for j in others), dc.GAP)

    def test_receivers_and_sources_sit_on_every_grid(self):
        """観測点はどの格子でも格子点で，吸収境界の内側にあり，クラックから離れている．分けた力の和は元の力．"""
        points = dc.receivers()
        centres, normals = dc.discs()
        self.assertGreater(min(dm.to_disc(points, c, n).min() for c, n in zip(centres, normals)), 0.5)
        for cells in dc.SIZES:
            spot = dc.grid_of(cells)
            np.testing.assert_allclose((spot['receivers'] - spot['origin']) / cells, points, atol=1e-12)
            self.assertGreaterEqual(spot['receivers'].min(), dc.LAYER)
            self.assertLessEqual(spot['receivers'].max(), spot['n'] - dc.LAYER)
            where, forces = dc.sources(cells)
            np.testing.assert_allclose(forces.sum(0), dc.FORCE, atol=1e-12)
            np.testing.assert_allclose(where * cells, spot['nodes'] - spot['origin'], atol=1e-12)
        self.assertEqual(dc.sources(0)[0].shape, (1, 3))

    def test_tones_give_back_the_waveform(self):
        """波形を角周波数ごとの値に直して足し合わせると，元の波形に戻る．包絡線は波形の振幅を囲む．"""
        when = 0.04 * (np.arange(int(dc.END / 0.04)) + 0.5)
        pulse = dc.source_series(when - 6.0)[:, None, None] * np.array([[[1.0, 0.5, -0.2]]])
        values = dc.to_tones(when, pulse)
        np.testing.assert_allclose(dc.from_tones(values, when), pulse, atol=2e-3)
        cover = np.sqrt(dc.envelope(values, when) / (1.0 + 0.25 + 0.04))
        self.assertGreater((cover - np.abs(pulse[:, 0, 0])).min(), -2e-3)
        self.assertAlmostEqual(cover.max(), 1.0, delta=0.01)

    def test_bands_share_the_spectrum(self):
        """隣り合う帯域の重みは，境目で足して 1 になる．"""
        omega = dc.tones()[0].real
        total = sum(dc.passing(band) for band in dc.BANDS)
        inside = (omega > 0.7 * 2 ** dc.EDGE) & (omega < 5.6 / 2 ** dc.EDGE)
        np.testing.assert_allclose(total[inside], 1.0, atol=1e-12)
        self.assertGreater(dc.passing('middle')[np.abs(omega - 2.0).argmin()], 0.999)
        self.assertLess(dc.passing('middle')[np.abs(omega - 4.0).argmin()], 1e-3)        # 隣の帯域の中心では 0

    def test_random_field(self):
        """ゆらぎの場：もとの場の標準偏差は 1．与える範囲の外では 0．格子を変えても同じ場になる．"""
        for name, setting in dc.MEDIA.items():
            base = np.fft.ifftn(dc.base_spectrum(setting['shape'], setting['correlation']))
            self.assertLess(np.abs(base.imag).max(), 1e-12)
            self.assertAlmostEqual(base.real.std(), 1.0, delta=1e-9)
        coarse, fine = dc.fluctuation('exponential', 6), dc.fluctuation('exponential', 12)
        n = dc.grid_of(6)['n']
        x = (np.arange(n) - n // 2 + 0.5) / 6
        r = np.sqrt(x[:, None, None] ** 2 + x[None, :, None] ** 2 + x[None, None, :] ** 2)
        self.assertEqual(np.abs(coarse[(r > dc.COVER[1]) | (r < dc.HOLE[0])]).max(), 0.0)
        self.assertLessEqual(np.abs(coarse).max(), dc.CLIP * dc.MEDIA['exponential']['strength'])
        inside = (r > 1.5) & (r < 4.0)
        self.assertAlmostEqual(coarse[inside].std() / dc.MEDIA['exponential']['strength'], 1.0, delta=0.35)
        # 細かい格子の 8 個の箱の平均は，粗い格子の箱の値にほぼ等しい（細かい格子の領域に入る範囲で比べる）
        m = dc.grid_of(12)['n'] // 2
        first = n // 2 - m // 2
        part = (slice(first, first + m),) * 3
        merged = fine.reshape(m, 2, m, 2, m, 2).mean((1, 3, 5))
        self.assertGreater(np.corrcoef(merged[inside[part]], coarse[part][inside[part]])[0, 1], 0.98)

    def test_grid_models(self):
        """差分法の媒質：クラックの箱は重ならず，ランダム媒質は速度の比が一定で，範囲の外は母岩のまま．"""
        dry, liquid = dc.build(8, 'dry'), dc.build(8, 'liquid')
        self.assertEqual(len(np.unique(dry.cells)), len(dry.cells))
        self.assertGreater(len(dry.cells), len(liquid.cells) * 0.9)
        self.assertLess(len(dc.build(8, 'dry', 0.9).cells), 0.9 * len(dry.cells))        # 半径を変えた計算
        self.assertEqual(dc.grid_path((8, 'dry', 0.9)).name, 'grid_8_dry_0.9.npz')
        rough = dc.build(6, 'gaussian')
        weaker = dc.build(6, 'gaussian', 0.5 * dc.MEDIA['gaussian']['strength'])
        self.assertLess(weaker.shear.max() / weaker.shear.min(), rough.shear.max() / rough.shear.min())
        np.testing.assert_allclose(rough.lame, rough.shear, rtol=1e-6)                  # P波と S波の速度の比は √3 のまま
        self.assertGreater(rough.density.min(), 0.5)
        self.assertEqual(float(rough.density[0, 0, 0]), 1.0)
        self.assertGreater(rough.shear.max() / rough.shear.min(), 1.5)

    def test_accuracy_on_a_small_cluster(self):
        """クラック 3 枚で，エネルギーの釣り合いが 1 になり，展開の次数と積分点を増やした解との差が小さい．"""
        with mock.patch.multiple(dc, COUNT=3, SPHERE=1.8, CHECKED=(2.0,)), contextlib.redirect_stdout(io.StringIO()):
            (omega, balance, change), = dc.accuracy()
        self.assertEqual(omega, 2.0)
        np.testing.assert_allclose(balance, 1.0, atol=1e-4)
        self.assertLess(max(change), 1e-4)

    def test_two_methods_agree_on_a_small_cluster(self):
        """小さい設定（クラック 3 枚，周期の長い波，半径あたり 6 格子）で，差分法の波形が境界積分法の波形に合う．

        クラックどうしの相互作用を消した解（1 枚ずつの散乱の和）は，差分法の波形に合わない．
        """
        small = dict(COUNT=3, SPHERE=1.8, DISTANCE=3.5, SNAP=0.5, HALF=4.0, END=18.0, DAMPING=1 / 6, PERIOD=36.0,
                     PEAK=1.0, DELAY=6.4, TOP=3.5, SIZES=(6,), SPREADS=(0, 6), SHOWN=6, CODA=(13.0, 17.0))
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(dc, 'FOLDER', Path(folder)), \
                mock.patch.multiple(dc, **small):
            centres, normals = dc.discs()
            self.assertEqual(len(centres), 3)
            omega = dc.tones()[0]
            for index in range(len(omega)):
                dc.solve_tone(index, quiet=True)
            for medium in ('none', 'dry', 'gas', 'liquid'):
                dc.compute((6, medium), quiet=True)
            for medium in ('dry', 'gas', 'liquid'):
                whole, scattered, energy = dc.compare(6, medium)
                self.assertLess(whole, 0.08)
                self.assertLess(scattered, 0.25)
                self.assertLess(abs(energy - 1), 0.2)
            # 震源を 1 点にした解と，27 個に分けた解の違いは小さい
            point, spread = dc.exact_tones('dry', 0), dc.exact_tones('dry', 6)
            self.assertLess(np.abs(point - spread).max() / np.abs(point).max(), 0.1)
            # 相互作用を入れない解．行列の相互作用の部分を 0 にして解いたものと同じになる
            where, force = dc.sources(6)
            alone = []
            for w in omega:
                system = dm.Coupled(centres, normals, *dc.UNIT.wavenumbers(w))
                system.coupling[:] = 0
                alone.append(system.radiate(system.solve(system.load(where, force)), dc.receivers()))
            single = dc.separate(6)
            np.testing.assert_allclose(single['dry'] - dc.exact_tones('none', 6), -1j * omega[:, None, None] * np.array(alone),
                                       atol=1e-9 * np.abs(single['dry']).max())
            base, run = np.load(dc.grid_path((6, 'none'))), np.load(dc.grid_path((6, 'dry')))
            when = base['time']
            seen = run['seen'].astype(float) - base['seen']
            separate = dc.from_tones(dc.shaped(single['dry'] - dc.exact_tones('none', 6), when, base['series']), when)
            self.assertGreater(dc.misfit(seen, separate), 0.2)
            self.assertLess(dc.compare(6, 'dry')[1], 0.15)
            # 表と，図に使う波形と包絡線の書き出し
            with mock.patch.object(dc, 'RESULTS', Path(folder)), contextlib.redirect_stdout(io.StringIO()):
                dc.table()
            read = lambda name: list(csv.DictReader(io.StringIO((Path(folder) / name).read_text())))
            self.assertEqual([r['medium'] for r in read('disc_cluster.csv')], ['dry', 'gas', 'liquid'])
            self.assertEqual(len(read('disc_cluster_summary.csv')), 2 * 3 * 4)             # 方法 2 × 中身 3 × 帯域 4
            wave, cover = read('disc_cluster_waveform.csv'), read('disc_cluster_envelope.csv')
            self.assertEqual(len(wave), int(round(dc.END / dc.SAMPLE)) + 1)
            for key in ('none_exact6_axis_radial', 'dry_exact6_side_across', 'liquid_grid6_side_radial'):
                self.assertIn(key, wave[0])
            for key in ('none_grid6_all', 'gas_exact6_low', 'liquid_grid6_high'):
                self.assertIn(key, cover[0])
            self.assertAlmostEqual(max(float(r['none_exact6_all']) for r in cover), 1.0, delta=1e-3)
            # 母岩だけなら，力の向きの観測点の動径成分（P波）と，垂直な向きの観測点の横の成分（S波）が大きい
            peak = lambda key: max(abs(float(r[key])) for r in wave)
            self.assertGreater(peak('none_exact6_side_across'), 5 * peak('none_exact6_side_radial'))
            self.assertGreater(peak('none_exact6_axis_radial'), 5 * peak('none_exact6_axis_across'))


if __name__ == '__main__':
    unittest.main()
