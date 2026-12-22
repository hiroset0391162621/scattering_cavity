import unittest

import numpy as np

import validation.envelope_data as data
from validation import envelope_compare as ec

SAVED = all((data.FOLDER / f'{case}_{seed}.npz').exists() for case in ec.MEDIA for seed in data.SEEDS)
NEEDS = '保存した波形（validation/results/envelopes）がない'


class EnvelopeCompareTest(unittest.TestCase):
    """5 つの媒質の波形と包絡線の比較（validation/envelope_compare.py）：包絡線から読む量，全帯域の記録，表の値．"""

    def setUp(self):
        self.time = np.arange(0.0, 80.0, 0.25)
        self.plain = 2.0 * np.exp(-(self.time - 12.0) ** 2 / 8.0)           # 散乱体のない場合．山は時刻 12，高さ 2

    def envelope(self, level, life):
        """高さ 1 の山（時刻 13.5）と，時刻 25 から始まるコーダ（時刻 40 で level，1/e になる時間 life）．"""
        time = self.time
        return np.exp(-(time - 13.5) ** 2 / 8.0) + np.where(time >= 25.0, level * np.exp(-(time - 40.0) / life), 0.0)

    def test_measures_recover_what_was_put_in(self):
        """山の高さと遅れ，直達波の直後の大きさ，コーダの大きさと減り方を，作った包絡線から読み戻す．

        大きさは，散乱体のない場合の最大値（ここでは 2）を 1 とした値になる．
        """
        level, life = 0.02, 30.0
        found = ec.measures(self.time, self.envelope(level, life), self.plain, (4.0, 8.0))
        self.assertAlmostEqual(found['peak'], 0.5, places=12)
        self.assertAlmostEqual(found['delay'], 1.5, places=12)
        window = (self.time >= 16.0) & (self.time <= 20.0)                  # 山（時刻 12）の 4–8 あと
        self.assertAlmostEqual(found['early'], np.exp(-(self.time[window] - 13.5) ** 2 / 8.0).mean() / 2.0, places=12)
        mean = level * life / 16.0 * (1 - np.exp(-16.0 / life))             # 時刻 40–56 の平均（積分での値）
        self.assertAlmostEqual(found['coda'] / (mean / 2.0), 1.0, places=2)
        self.assertAlmostEqual(found['decay'], life, places=6)

    def test_growing_coda_has_no_decay_time(self):
        found = ec.measures(self.time, self.envelope(0.02, -50.0), self.plain, (4.0, 8.0))
        self.assertEqual(found['decay'], float('inf'))

    def test_spread_is_the_standard_error(self):
        self.assertAlmostEqual(ec.spread([1.0, 2.0, 3.0, 4.0]), np.std([1.0, 2.0, 3.0, 4.0], ddof=1) / 2.0)
        self.assertTrue(np.isnan(ec.spread([1.0, float('inf'), 3.0])))

    def test_all_band_source_is_a_ricker_pulse_inside_the_computed_frequencies(self):
        """全帯域の記録の震源のスペクトルは，計算した周波数の下端で 0 から立ち上がり，ka = 2 で最大になり，上端でほぼ 0．"""
        weight = ec.spectrum(data.OMEGA, 'all')
        w = data.OMEGA.real
        self.assertEqual(weight[0], 0.0)
        self.assertLess(abs(w[np.argmax(weight)] - ec.PEAK), w[1] - w[0])
        self.assertLess(weight[-1], 2e-3 * weight.max())
        above = w >= ec.RISE[1]
        np.testing.assert_allclose(weight[above], (w[above] / ec.PEAK) ** 2 * np.exp(1 - (w[above] / ec.PEAK) ** 2), rtol=1e-12)
        self.assertTrue((np.diff(weight[~above]) > 0).all())
        for band in data.BANDS:                                             # 帯域ごとの記録は，もとの波形のまま
            np.testing.assert_array_equal(ec.spectrum(data.OMEGA, band), data.band_weight(data.OMEGA, band))

    def test_shape_spread_measures_a_constant_factor(self):
        """包絡線の形のばらつきは，配置の平均の c 倍の包絡線で |ln c| になる．"""
        time = np.arange(0.0, 60.0, 0.05)
        plain = np.exp(-(time - 12.0) ** 2)
        mean = 0.3 * np.exp(-(time - 12.5) ** 2) + 0.05 * np.exp(-time / 40.0)
        e = dict(time=time, plain=plain[None], mean=mean[None], each=np.array([mean[None] * 1.2, mean[None] / 1.5]))
        np.testing.assert_allclose(ec.shape_spread(e, 0), [np.log(1.2), np.log(1.5)], rtol=1e-12)

    def test_mixture_weights_reproduce_the_p_share(self):
        """重みつきの和の重みは，和が 1 で，P波の割合が目的の震源の値になる．力の震源では，爆発 1/6，断層型 5/6．"""
        first, second = ec.mixture()
        self.assertAlmostEqual(first + second, 1.0, places=12)
        self.assertAlmostEqual(first * data.P_SHARE['explosion'] + second * data.P_SHARE['couple'], data.P_SHARE['force'],
                               places=12)
        self.assertAlmostEqual(first, 1 / 6, places=12)

    def test_jackknife_of_a_mean_is_its_standard_error(self):
        values = np.array([1.0, 2.0, 4.0, 7.0, 11.0])
        self.assertAlmostEqual(ec.jackknife(values, np.mean), np.std(values, ddof=1) / np.sqrt(len(values)), places=12)

    def test_random_media_have_no_force_source(self):
        self.assertEqual(ec.computed('dry'), ec.KINDS)
        self.assertEqual(ec.computed('gaussian'), ('explosion', 'couple'))
        self.assertEqual(sorted(ec.KINDS), sorted(data.SOURCES))

    @unittest.skipUnless(SAVED, NEEDS)
    def test_radiated_energy_and_p_share(self):
        """外の円の流れから測った P波の割合は，遠方の解の値（爆発 1，力 1/4，断層型 1/10）に合う．帯域ごとの記録では，
        散乱体のない場合の最大値 ÷ radiated が，エネルギーの解析（validation.envelope_data.observed）の値に合う．"""
        for source in ec.KINDS:
            self.assertAlmostEqual(ec.radiated('all', source)[1], data.P_SHARE[source], delta=0.003)
            unit = ec.envelopes('dry', 'middle', source)['top'] / ec.radiated('middle', source)[0]
            np.testing.assert_allclose(unit, ec.emitted('dry', 'middle', source)[1], rtol=2e-3)

    @unittest.skipUnless(SAVED, NEEDS)
    def test_partition_adds_up_to_the_envelope(self):
        """動径成分と接線成分の和は，包絡線（envelopes）に等しい．散乱体がなければ，方位依存は断層型と力で 0.5，爆発で 0．"""
        for case, source in (('liquid', 'force'), ('exponential', 'explosion')):
            p, e = ec.partition(case, source), ec.envelopes(case, 'all', source)
            both = (p['radial'] + p['transverse']) * ec.radiated('all', source)[0]
            np.testing.assert_allclose(both, e['each'] * e['top'][None, :, None], rtol=1e-9)
        for source, known in (('couple', 0.5), ('force', 0.5), ('explosion', 0.0)):
            self.assertAlmostEqual(ec.source_measures('dry', source)[0]['pattern_plain'], known, delta=0.01)

    @unittest.skipUnless(SAVED, NEEDS)
    def test_force_is_a_weighted_sum_of_explosion_and_couple(self):
        """力の震源の包絡線は，爆発 1/6 と断層型 5/6 の和に合う：どの時間帯でも 1 割以内，全体のエネルギーは 4% 以内．
        断層型だけ，爆発だけと比べるより，形の違いが小さい．"""
        for case in ec.CRACKED:
            for ring in range(len(data.RINGS)):
                ratios, apart = ec.superposition(case, ring)
                for name, (ratio, _) in ratios.items():
                    self.assertLess(abs(ratio - 1), 0.04 if name == 'whole' else 0.1, msg=f'{case} {ring} {name}')
                self.assertLess(apart['sum'], apart['couple'])
                self.assertLess(apart['couple'], apart['explosion'])

    @unittest.skipUnless(SAVED, NEEDS)
    def test_source_table_values(self):
        """ノートの表の値（距離 12，全帯域）を保つ．どの媒質も配置 6 通りを使い，ランダム媒質に力の震源の行はない．"""
        found = {(r['case'], r['source']): r for r in ec.source_rows() if r['radius'] == '12'}
        self.assertEqual(set(found), set(SOURCE_EXPECTED))
        for key, (peak, ratio, level, across) in SOURCE_EXPECTED.items():
            self.assertEqual(found[key]['layouts'], len(data.SEEDS))
            for name, known, delta in (('peak', peak, 6e-4), ('peak_coda', ratio, 6e-3), ('coda_energy', level / 1000, 6e-7),
                                       ('transverse_direct', across, 6e-4)):
                self.assertAlmostEqual(float(found[key][name]), known, delta=delta, msg=f'{key} {name}')

    @unittest.skipUnless(SAVED, NEEDS)
    def test_coda_forgets_the_source_except_for_liquid_filled_cracks(self):
        """出したエネルギーあたりのコーダは，空，ガス入り，ガウス型では震源の種類によらず（どの距離でも 8% 以内），指数関数型では
        爆発がやや小さい．液体入りのクラックに爆発の震源を置いたときだけ，はっきり小さい．液体入りと空の違いは，爆発で最も大きい．"""
        ratios = ec.source_ratio_rows()
        pick = lambda **want: [r for r in ratios if all(r[key] == value for key, value in want.items())]
        value = lambda r: float(r['ratio'])
        for case in ('dry', 'gas', 'gaussian'):
            for r in pick(kind='source', case=case, record='all'):
                self.assertLess(abs(value(r) - 1), 0.08, msg=f"{case} {r['source']} {r['radius']}")
        for r in pick(kind='source', case='exponential', record='all'):
            self.assertTrue(0.88 < value(r) < 0.95)
        for r in pick(kind='source', case='liquid', source='explosion', record='all'):
            self.assertLess(value(r) + 2 * float(r['error']), 0.75)
        for r in pick(kind='source', case='liquid', source='force', record='all'):
            self.assertTrue(0.85 < value(r) < 0.97)
        for case in ec.RANDOM:                                              # 力の震源の見積もりは，断層型とほぼ同じ
            for r in pick(kind='predicted', case=case, record='all'):
                self.assertLess(abs(value(r) - 1), 0.02)
        liquid = {r['source']: r for r in pick(kind='filling', case='liquid', record='all', radius='12', quantity='coda')}
        self.assertLess(value(liquid['explosion']) + 2 * float(liquid['explosion']['error']),
                        value(liquid['couple']) - 2 * float(liquid['couple']['error']))
        self.assertLess(value(liquid['explosion']), value(liquid['force']))
        gas = [value(r) for r in pick(kind='filling', case='gas', record='low', radius='12', quantity='coda')]
        self.assertEqual(len(gas), 3)
        self.assertTrue(all(0.5 < ratio < 0.65 for ratio in gas))            # ガス入りと空の違いは，どの震源でも同じ程度

    @unittest.skipUnless(SAVED, NEEDS)
    def test_differences_from_random_media_by_source(self):
        """5 節の 3 つの違いを，震源の種類ごとに見る．直達波の直後 ÷ コーダは，爆発でも断層型でも，ランダム媒質の方が空や
        ガス入りのクラックの群より大きい．コーダの帯域の比（高い ÷ 低い，出したエネルギーあたり）は，どの震源でも，ガウス型の
        媒質だけが 1 よりはっきり小さい．山の遅れは，断層型ではランダム媒質の方が大きいが，爆発では，空のクラックの群が
        いちばん大きい．断層型と爆発の帯域の比は，table の band_emitted と同じ量である．"""
        found = {(r['case'], r['source']): r for r in ec.source_rows() if r['radius'] == '12'}
        number = lambda case, source, key: float(found[case, source][key])
        for source in ec.SOURCES:
            for other in ec.RANDOM:
                for case in ('dry', 'gas'):
                    self.assertGreater(number(other, source, 'early_coda') - number(case, source, 'early_coda'),
                                       3 * (number(other, source, 'early_coda_error') + number(case, source, 'early_coda_error')))
        for (case, source), r in found.items():
            self.assertAlmostEqual(float(r['early_coda']), float(r['early']) / float(r['coda']), delta=1e-4)
        for other in ec.RANDOM:
            self.assertGreater(number(other, 'couple', 'delay'), 1.0)
            self.assertLess(number(other, 'explosion', 'delay'), 0.6)
            for case in ec.CRACKED:
                self.assertLess(number(case, 'couple', 'delay'), 0.25)
        self.assertGreater(number('dry', 'explosion', 'delay'), 5.0)
        ratios = ec.source_ratio_rows()
        band = {(r['case'], r['source']): r for r in ratios if r['kind'] == 'band' and r['radius'] == '12'}
        self.assertEqual(set(band), set(found))
        for (case, source), r in band.items():
            if case == 'gaussian':
                self.assertLess(float(r['ratio']) + 2 * float(r['error']), 0.65)
            else:
                self.assertGreater(float(r['ratio']), 0.85, msg=f'{case} {source}')
        known = {(r['case'], r['source']): float(r['ratio']) for r in ec.ratio_rows()
                 if r['kind'] == 'band_emitted' and r['radius'] == '12'}
        for key, ratio in known.items():
            self.assertAlmostEqual(float(band[key]['ratio']) / ratio, 1.0, delta=5e-3, msg=str(key))

    @unittest.skipUnless(SAVED, NEEDS)
    def test_radiation_pattern_is_gone_soon_after_the_direct_wave(self):
        """放射の方位依存（散乱体がなければ 0.5）は，直達波の時間帯に 0.15–0.46 まで減り，その 2–6 あとには 0.1 より小さい．
        液体入りのクラックに力の震源を置いたときだけ，0.2 ほど残る．コーダでは，どの場合も 0.07 より小さい．"""
        found = {(r['case'], r['source']): r for r in ec.source_rows() if r['radius'] == '12'}
        for (case, source), r in found.items():
            self.assertLess(float(r['pattern_coda']), 0.07)
            if source == 'explosion':                                       # 方位依存のない震源．ばらつきの目安
                self.assertLess(float(r['pattern_direct']), 0.1)
                continue
            self.assertTrue(0.15 < float(r['pattern_direct']) < 0.46, msg=f'{case} {source}')
            if (case, source) == ('liquid', 'force'):
                self.assertTrue(0.15 < float(r['pattern_after']) < 0.3)
            else:
                self.assertLess(float(r['pattern_after']), 0.1, msg=f'{case} {source}')

    @unittest.skipUnless(SAVED, NEEDS)
    def test_source_figure_columns(self):
        """震源の種類の図に使う列．断層型の波形の観測点は，ほかの図の観測点 B と同じ．ランダム媒質に力の震源の列はない．"""
        self.assertEqual(ec.source_receiver('couple')[0], ec.representative('S')[0])
        traces, cover = ec.figure_source_waves(), ec.figure_source_envelopes()
        for source in ec.KINDS:
            self.assertEqual(len(traces[f'none_{source}']), len(traces['time']))
            self.assertAlmostEqual(np.nanmax(cover[f'none_{source}']), 1.0, delta=3e-3)       # 図の刻みは，計算の刻みより粗い
            for case in ec.MEDIA:
                self.assertEqual(f'{case}_{source}' in traces, source in ec.computed(case))
                self.assertEqual(f'{case}_{source}_energy' in cover, source in ec.computed(case))
        self.assertAlmostEqual(np.nanmax(cover['none_couple_energy']), 1.0, delta=3e-3)
        first, second = ec.mixture()
        for case in ec.MEDIA:
            np.testing.assert_allclose(cover[f'{case}_sum_energy'],
                                       first * cover[f'{case}_explosion_energy'] + second * cover[f'{case}_couple_energy'], rtol=1e-12)
        # 散乱体がなければ，爆発の波は動径成分だけで，震源から見てどの方位でも同じ．その山は，円周の平均の山に等しい
        self.assertAlmostEqual(np.abs(traces['none_explosion']).max(), 1.0, delta=0.05)

    @unittest.skipUnless(SAVED, NEEDS)
    def test_band_envelopes_are_those_of_the_energy_analysis(self):
        """帯域ごとの包絡線は，validation.envelope_data.observed の包絡線を，散乱体のない場合の最大値で割ったものに等しい．"""
        for case in ('gas', 'exponential'):
            e, d = ec.envelopes(case, 'middle'), data.observed(case, 'middle', 'couple')
            np.testing.assert_allclose(e['time'], d['time'], atol=1e-9)
            np.testing.assert_allclose(e['mean'], d['energy'] / d['homogeneous'].max(1)[:, None], rtol=1e-9)
            np.testing.assert_allclose(e['plain'].max(1), 1.0, rtol=1e-12)

    @unittest.skipUnless(SAVED, NEEDS)
    def test_gas_layouts_are_the_dry_ones(self):
        """ガス入りのクラックの群は，同じ番号の空のクラックの群と，クラックの位置，向き，観測点，入射波が同じ．"""
        for seed in data.SEEDS:
            dry, gas = (np.load(data.FOLDER / f'{case}_{seed}.npz') for case in ('dry', 'gas'))
            for key in ('omega', 'x', 'z', 'ring', 'incident', 'crack_x', 'crack_z', 'crack_angle', 'crack_half_length'):
                np.testing.assert_array_equal(dry[key], gas[key])
            self.assertGreater(np.abs(dry['scattered'] - gas['scattered']).max(), 1e-3 * np.abs(dry['scattered']).max())

    @unittest.skipUnless(SAVED, NEEDS)
    def test_table_values(self):
        """ノートの表の値（断層型の震源，距離 12，全帯域）を保つ．どの媒質も配置 6 通りを使う．"""
        found = {r['case']: r for r in ec.rows() if (r['source'], r['record'], r['radius']) == ('couple', 'all', '12')}
        for case, (peak, delay, early, coda, scattered) in EXPECTED.items():
            self.assertEqual(found[case]['layouts'], len(data.SEEDS))
            for key, known, digits in (('peak', peak, 2), ('delay', delay, 2), ('early', early / 100, 3),
                                       ('coda', coda / 100, 3), ('scattered', scattered, 2)):
                self.assertAlmostEqual(float(found[case][key]), known, delta=0.6 * 10 ** -digits, msg=f'{case} {key}')

    @unittest.skipUnless(SAVED, NEEDS)
    def test_gas_differs_from_dry_mainly_in_the_low_band(self):
        """ガス入りのコーダは，低い帯域で空の 6 割ほどで，中と高い帯域では差が 1 割以内．液体入りは，どの帯域でも約半分以下．"""
        ratios = {(r['case'], r['record']): r for r in ec.ratio_rows()
                  if (r['kind'], r['source'], r['radius'], r['quantity']) == ('medium', 'couple', '12', 'coda')}
        low, middle, high = (float(ratios['gas', band]['ratio']) for band in data.BANDS)
        self.assertLess(low + 2 * float(ratios['gas', 'low']['error']), 1.0)
        for band, value in (('middle', middle), ('high', high)):
            self.assertLess(abs(value - 1.0), 0.1)
        for band in data.BANDS:
            self.assertLess(float(ratios['liquid', band]['ratio']) + 2 * float(ratios['liquid', band]['error']), 0.65)

    @unittest.skipUnless(SAVED, NEEDS)
    def test_only_the_gaussian_medium_loses_its_high_band_coda(self):
        """コーダの比（高い帯域 ÷ 低い帯域．断層型，距離 12）は，ガウス型だけが小さい．ノートの表の値を保つ．"""
        ratios = {(r['kind'], r['case']): r for r in ec.ratio_rows()
                  if (r['source'], r['radius'], r['record']) == ('couple', '12', 'high/low')}
        for case, (plain, emitted) in BAND_RATIOS.items():
            self.assertAlmostEqual(float(ratios['band', case]['ratio']), plain, delta=0.006)
            self.assertAlmostEqual(float(ratios['band_emitted', case]['ratio']), emitted, delta=0.006)
        for kind in ('band', 'band_emitted'):                               # 2 通りの値は，媒質によらない倍率だけ違う
            gaussian = ratios[kind, 'gaussian']
            self.assertLess(float(gaussian['ratio']) + 2 * float(gaussian['error']),
                            min(float(ratios[kind, case]['ratio']) for case in ec.MEDIA if case != 'gaussian'))
        factor = [float(ratios['band_emitted', case]['ratio']) / float(ratios['band', case]['ratio']) for case in ec.MEDIA]
        np.testing.assert_allclose(factor, factor[0], rtol=2e-3)

    @unittest.skipUnless(SAVED, NEEDS)
    def test_shown_receivers_are_typical_of_their_directions(self):
        """波形の図に使う観測点 A，B は，P波，S波が強く出る方位にあり，直達波の振幅がどの媒質でも円周上の 16–84% の範囲に入る．"""
        for kind in ec.PARTS:
            azimuth, seen = ec.representative(kind)
            self.assertGreater(ec.PARTS[kind][0](np.radians(azimuth)), ec.LOBE - 0.02)      # 方位は度に丸めてある
            self.assertEqual(len(seen), len(ec.MEDIA))
            for values in seen.values():
                low, high = np.percentile(list(values.values()), [16, 84])
                self.assertTrue(low <= values[azimuth] <= high)

    @unittest.skipUnless(SAVED, NEEDS)
    def test_figure_columns(self):
        """図に使う波形と包絡線．散乱体のない場合の包絡線の最大値は 1 で，波形の振幅の単位はその平方根．"""
        spots, traces = ec.figure_waves()
        cover = ec.figure_envelopes()
        self.assertEqual(set(spots), {'A', 'B'})
        self.assertAlmostEqual(np.nanmax(cover['none_all']), 1.0, delta=2e-3)       # 図の刻みは，計算の刻みより粗い
        for record in ec.RECORDS:
            for case in ec.MEDIA:
                self.assertEqual(len(cover[f'{case}_{record}']), len(cover['time']))
        self.assertTrue(np.isnan(cover['dry_low'][-1]) and not np.isnan(cover['dry_all'][-1]))      # 低い帯域の記録は短い
        for case in ('none',) + ec.MEDIA:
            for name in ('A_radial', 'A_transverse', 'B_radial', 'B_transverse'):
                self.assertEqual(len(traces[f'{case}_{name}']), len(traces['time']))
        # 散乱体がなければ，A の動径成分（P波）と B の接線成分（S波）が大きく，残りの 2 つは小さい
        size = {name: np.abs(traces[f'none_{name}']).max() for name in ('A_radial', 'A_transverse', 'B_radial', 'B_transverse')}
        self.assertLess(size['B_radial'], 0.25 * size['A_radial'])
        self.assertLess(size['A_transverse'], 0.25 * size['B_transverse'])


# ノートの表の値：媒質ごとの (最大値, 最大になる時刻の遅れ, 直達波の直後 × 100, コーダ × 100, 散乱波のエネルギーの比)
EXPECTED = {'dry': (0.239, 0.15, 12.36, 7.81, 3.18), 'gas': (0.277, 0.20, 12.37, 7.30, 3.18),
            'liquid': (0.517, 0.10, 7.67, 4.10, 2.02), 'exponential': (0.296, 1.15, 10.80, 4.53, 2.93),
            'gaussian': (0.316, 1.05, 10.11, 3.80, 2.87)}
# 震源の種類ごとの表の値（距離 12，全帯域）：(山の大きさ, 山 ÷ コーダ, コーダ ÷ 出したエネルギー × 1000, 直達波の時間帯の接線成分の割合)
SOURCE_EXPECTED = {('dry', 'explosion'): (0.2201, 1.771, 0.5159, 0.2361), ('gas', 'explosion'): (0.2273, 2.009, 0.4697, 0.2061),
                   ('liquid', 'explosion'): (0.7278, 19.593, 0.1542, 0.0621),
                   ('exponential', 'explosion'): (0.4077, 6.265, 0.2702, 0.1734),
                   ('gaussian', 'explosion'): (0.3154, 5.245, 0.2497, 0.2458),
                   ('dry', 'force'): (0.2488, 2.639, 0.4959, 0.7094), ('gas', 'force'): (0.2926, 3.466, 0.4440, 0.7395),
                   ('liquid', 'force'): (0.5549, 12.447, 0.2345, 0.8759),
                   ('dry', 'couple'): (0.2391, 3.062, 0.5065, 0.7279), ('gas', 'couple'): (0.2769, 3.791, 0.4737, 0.7534),
                   ('liquid', 'couple'): (0.5166, 12.588, 0.2662, 0.8834),
                   ('exponential', 'couple'): (0.2963, 6.542, 0.2937, 0.7421),
                   ('gaussian', 'couple'): (0.3161, 8.314, 0.2465, 0.7151)}
# コーダの比（高い帯域 ÷ 低い帯域）：(散乱体のない場合の最大値を 1 とした値の比, 出したエネルギーあたりの値の比)
BAND_RATIOS = {'dry': (0.247, 0.901), 'gas': (0.420, 1.533), 'liquid': (0.451, 1.644), 'exponential': (0.463, 1.688),
               'gaussian': (0.120, 0.439)}

if __name__ == '__main__':
    unittest.main()
