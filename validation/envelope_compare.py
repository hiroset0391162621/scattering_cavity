"""2 次元の 5 つの媒質の波形と包絡線を並べて比べる．クラックの群（空，ガス入り，液体入り）と，ランダム媒質（指数関数型，ガウス型）．

    python3 -m validation.envelope_compare table        # 包絡線から読んだ量と比，図に使う波形と包絡線（results/envelope_compare*.csv）
    python3 -m validation.envelope_compare receivers    # 観測点 1 つずつの直達波の振幅のばらつきと，波形の図に使う観測点
    python3 -m validation.envelope_compare layouts      # 配置ごとの値のばらつき（配置 1 つ ÷ 配置 6 通りの平均）
    python3 -m validation.envelope_compare theory       # クラックの理論による平均自由行程（帯域ごと）
    python3 -m validation.envelope_compare accuracy --workers 3     # 境界積分法の確認（計算に使った配置 1．約 1.5 分）
    python3 -m validation.envelope_compare sources      # 震源の種類（爆発，力，断層型）による違い（results/envelope_compare_source*.csv）

保存してある波形（results/envelopes．validation.envelope_data と validation.random_medium が作る）だけを使う．クラックの群は
境界積分法（crackscatter.direct），ランダム媒質は差分法（validation.finite_difference）の結果である．震源，観測点の円，
周波数は 5 つの媒質で同じなので，波形と包絡線をそのまま重ねて比べられる．ガス入りのクラックの群は，この比較のために
計算した（python3 -m validation.envelope_data run --case gas）．クラックの位置と向きは，空，液体入りと同じである．

記録は 4 通り作る．どれも，保存してある周波数ごとの応答に，震源の時間関数のスペクトルを掛けて時間波形に直したものである．

    all                 全帯域．震源の時間関数はリッカー波形で，スペクトルの中心は ka = 2．計算した周波数の下端（ka = 0.52）から
                        ka = 0.7 までは，なめらかに立ち上げる（それより低い成分は計算していない）
    low, middle, high   帯域ごと．validation.envelope_data の帯域（ka = 0.7–1.4，1.4–2.8，2.8–5.6）と同じ波形

包絡線は，速度の 2 成分の解析信号の絶対値の 2 乗の和を，同じ円の上の観測点について平均し，さらに配置 6 通りについて平均した
ものである．散乱体のない場合の最大値で割って示す（3 次元のクラック群の比較 validation.disc_cluster と同じ決め方）．帯域ごとの
記録では，validation.envelope_data.observed の包絡線（エネルギー密度 ÷ 震源が出したエネルギー）を，散乱体のない場合の
最大値で割ったものと同じになる．読む量は次のとおり．時刻は，震源の波形の中心を 0 とする．

    peak        包絡線の最大値（散乱体のない場合を 1 とする）
    delay       最大になる時刻 − 散乱体のない場合に最大になる時刻（刻みは，全帯域で 0.05，帯域ごとで 0.25）
    early       直達波の直後の大きさ．全帯域では，散乱体のない場合に最大になる時刻の 4–12 あとの平均（断層型の震源の
                距離 12 では時刻 16–24）．帯域ごとでは，震源の波形の長さの 1–2 倍あとの平均
    coda        コーダの大きさ．時刻 40–56 の平均
    decay       コーダが 1/e になる時間．時刻 40–56 の対数に直線を当てはめる
    scattered   散乱波のエネルギー ÷ 散乱体のない波のエネルギー．散乱波は，散乱体のある場合とない場合の波形の差．時刻 56 まで

early と coda は，散乱体のない場合の包絡線の最大値を 1 とした値である．unit は，その最大値を，エネルギー密度 ÷ 震源が出した
エネルギーで表したもの（帯域ごとの記録だけ）．early や coda に unit を掛けると，出したエネルギーあたりの値になり，震源の波形の
長さが違う帯域どうしでも比べられる．
誤差は，配置 1 つずつの包絡線から同じ量を読み，その標準偏差を配置の数の平方根で割ったもの．
比（媒質どうし，帯域どうし）は，配置 6 通りの平均の包絡線から読んだ量の比で，誤差は，配置ごとの比の標準誤差である．
配置ごとの値は results/envelope_compare_layouts.csv に残す．shape は，包絡線の形のばらつきで，配置 1 つの包絡線 ÷ 配置の平均
（どちらも幅 2 の移動平均）の対数の，時刻についての 2 乗平均の平方根である（散乱体のない場合の山の時刻から，時刻 56 まで）．

観測点 1 つの波形は，場所によって大きく変わる．波形の図（validation.synthetic_figures の compare_fillings と compare_media）には，
断層型の震源で P波が強く出る方位の観測点 A と，S波が強く出る方位の観測点 B を 1 つずつ使う．どちらも，直達波の振幅が 5 つの
媒質とも円周上の中央値に近い点である（representative）．

境界積分法の確認（accuracy）は，計算に使った配置 1 で，3 つの周波数（ka = 1.05，2.09，4.25）と 3 通りの中身について行う．
1 つは，エネルギーの釣り合い（平面波を入れたときの，遠くへ出ていく散乱波のエネルギー ÷ 入射波から失われたエネルギー）．
もう 1 つは，クラックの面のずれの展開の項数を増やして解き直した散乱波と，保存してある散乱波との差である．

震源の種類による違い（sources）は，全帯域の記録で見る．クラックの群には 3 種類の震源（爆発，力，断層型）の波形があり，
ランダム媒質には爆発と断層型の 2 種類がある（力の震源は計算していない）．震源が出すエネルギーのうち P波の割合は，
2 次元の遠方の解で，爆発 1，力 1/4，断層型 1/10 である（validation.envelope_data.P_SHARE）．新しい波形の計算はしない．
読む量は次のとおり（results/envelope_compare_sources.csv）．

    peak, delay, early, coda    上と同じ．その震源の，散乱体のない場合の包絡線の最大値を 1 とする
    peak_coda           peak ÷ coda．同じ記録の中の比なので，震源が出したエネルギーを知らなくても求まる
    early_coda          early ÷ coda．同じく，同じ記録の中の比．直達波のあとの減り方を表す
    coda_energy         コーダ（時刻 40–56）の大きさを，震源が散乱体のない母岩の中で出すエネルギー（radiated）で割ったもの．
                        震源の種類が違っても比べられる
    transverse_*        接線成分のエネルギーの割合．direct は直達波の時間帯（散乱体のない場合の山の前後 1.5），after は
                        そのすぐあと（山の 2–6 あと），coda は時刻 40–56
    pattern_*           放射の方位依存の残り方．エネルギーの方位分布の調和成分（断層型は 4 次，力と爆発は 2 次）の絶対値 ÷ 平均．
                        散乱体がなければ，断層型と力で 0.5，爆発で 0（pattern_plain）．調和成分を配置 6 通りについて複素数のまま
                        平均してから絶対値を取り，誤差は配置を 1 つずつ除いて求める．爆発の値は，方位依存がないときにも残る
                        ばらつきの目安になる

比（results/envelope_compare_source_ratios.csv）は 6 種類．誤差は，同じ番号の配置どうしの比の標準誤差である．

    source          coda_energy の，その震源 ÷ 断層型（同じ媒質）
    filling         peak と coda の，その媒質 ÷ 空のクラック（同じ震源）
    superposition   力の震源の包絡線 ÷（爆発と断層型の包絡線の重みつきの和）．時間帯ごと．円周で平均した包絡線が，出した
                    エネルギーのうち P波の分と S波の分だけで決まるなら，1 になる（重みは mixture：爆発 1/6，断層型 5/6）
    shape           その和（sum），断層型だけ（couple），爆発だけ（explosion）を，力の震源の包絡線と比べたときの，対数の差の
                    2 乗平均の平方根（配置の平均の包絡線．幅 2 の移動平均のあと．P波の到着から時刻 56 まで）
    predicted       coda_energy の 力 ÷ 断層型 を，爆発 ÷ 断層型 から mixture の重みで見積もったもの．ランダム媒質には力の
                    震源の波形がないので，これが見積もりになる
    band            coda_energy の，高い帯域 ÷ 低い帯域（同じ媒質，同じ震源）．帯域ごとの記録から求める．断層型と爆発の値は，
                    table の band_emitted と同じ量である（出したエネルギーの求め方が違うので，0.2% ほど違う）

図（validation.synthetic_figures の compare_sources）に使う波形は，震源の種類ごとに，主な直達波（爆発は P波で動径成分，力と
断層型は S波で接線成分）が強く出る方位の観測点 1 つのものである．断層型では，上の観測点 B と同じ点になる．

3 次元のクラック 40 枚の群での比較（validation.disc_cluster）とは，次の点が違う．
  ・観測点は，散乱体のある範囲（半径 40）の中にある．3 次元では，範囲の外にあった．
  ・配置（乱数）が 6 通りある．3 次元では 1 通りだった．
  ・クラックの群を差分法では計算していない（2 次元の差分法のプログラムは，クラックを扱えない）．
  ・帯域ごとの記録は，帯域ごとの震源の波形で作る．3 次元では，1 つの記録を帯域に分けた．
"""
import argparse
import csv
import functools
import warnings
from pathlib import Path

import numpy as np

import validation.envelope_data as data
from crackscatter import CrackSystem, Family, PlaneWave, energy_transport
from crackscatter.meanwave import run_many
from validation import one_stage, two_stage
from validation.dense_media import UNIT

RESULTS = Path(__file__).parent / 'results'
TABLE = RESULTS / 'envelope_compare.csv'
RATIOS = RESULTS / 'envelope_compare_ratios.csv'
WAVEFORMS = RESULTS / 'envelope_compare_waveform.csv'
ENVELOPES = RESULTS / 'envelope_compare_envelope.csv'
RECEIVERS = RESULTS / 'envelope_compare_receivers.csv'
LAYOUTS = RESULTS / 'envelope_compare_layouts.csv'
THEORY = RESULTS / 'envelope_compare_theory.csv'
ACCURACY = RESULTS / 'envelope_compare_accuracy.csv'
SOURCE_TABLE = RESULTS / 'envelope_compare_sources.csv'
SOURCE_RATIOS = RESULTS / 'envelope_compare_source_ratios.csv'
SOURCE_RECEIVERS = RESULTS / 'envelope_compare_source_receivers.csv'
SOURCE_WAVEFORMS = RESULTS / 'envelope_compare_source_waveform.csv'
SOURCE_ENVELOPES = RESULTS / 'envelope_compare_source_envelope.csv'
CRACKED = ('dry', 'gas', 'liquid')              # クラックの群．中身は validation.envelope_data.FILLINGS
RANDOM = ('exponential', 'gaussian')            # ランダム媒質．validation.random_medium.RANDOM と同じ
MEDIA = CRACKED + RANDOM
SOURCES = ('couple', 'explosion')               # ランダム媒質で計算してある震源（断層型と爆発）
RECORDS = ('all', *data.BANDS)                  # 記録の種類．全帯域と，帯域ごと
PEAK = 2.0                                      # 全帯域の記録の震源の時間関数（リッカー波形）の，スペクトルの中心の角周波数
RISE = (float(data.OMEGA[0].real), 0.7)         # この間で，リッカー波形のスペクトルをなめらかに立ち上げる（下端は計算した最低の周波数）
DELAY = 6.0                                     # 全帯域の記録で，計算の枠の中に震源の波形の中心を置く時刻
STEPS = {'all': 0.05, **{band: data.STEP for band in data.BANDS}}       # 時間波形の刻み
CODA = (40.0, 56.0)                             # コーダの大きさを読む時刻の範囲．どの帯域の記録にも入る
EARLY = (4.0, 12.0)                             # 全帯域の記録の，直達波の直後の範囲．散乱体のない場合の山からの時間
EARLY_BAND = (1.0, 2.0)                         # 帯域ごとの記録の，直達波の直後の範囲．震源の波形の長さを単位として，山からの時間
QUANTITIES = ('peak', 'delay', 'early', 'coda', 'decay', 'scattered')
LOBE = 0.9                                      # 断層型の震源の放射（P波は方位の 2 倍の余弦，S波は正弦の絶対値）がこれより強い観測点を使う
PARTS = {'P': (lambda angle: np.abs(np.cos(2 * angle)), 'radial'), 'S': (lambda angle: np.abs(np.sin(2 * angle)), 'transverse')}
RING, SEED = 1, 1                               # 表と図の主な円（距離 12）と，波形の図に使う配置
SHOWN, SHOWN_STEP = 60.0, 0.1                   # 図に使う波形と包絡線を保存する時刻の上限と，包絡線の刻み
SMOOTH = 2.0                                    # 配置ごとの包絡線を配置の平均と比べるときの，移動平均の幅
CHECKED = (8, 24, 57)                           # 境界積分法の確認に使う周波数の番号（ka = 1.05，2.09，4.25）
FINER = dict(extra_basis=5)                     # その確認で，面のずれの展開の項数を増やすときの設定（本計算は 3）
KINDS = ('explosion', 'force', 'couple')        # 震源の種類．出すエネルギーに占める P波の割合が大きい順（1，1/4，1/10）
HARMONIC = {'explosion': 2, 'force': 2, 'couple': 4}        # 放射の方位依存を見る調和成分の次数（爆発は，ばらつきの目安）
DIRECT = 1.5                                    # 直達波の時間帯：散乱体のない場合の山の前後，この時間
AFTER = (2.0, 6.0)                              # 直達波のすぐあとの時間帯．散乱体のない場合の山からの時間
# 震源の種類ごとの主な直達波：(波の種類, その波を見る成分, 方位ごとの放射の強さ)．力は +z の向きに働く
MAIN = {'explosion': ('P', 'radial', lambda angle: np.ones_like(angle)),
        'force': ('S', 'transverse', lambda angle: np.abs(np.cos(angle))),
        'couple': ('S', 'transverse', PARTS['S'][0])}
SOURCE_QUANTITIES = ('peak', 'delay', 'early', 'coda', 'peak_coda', 'early_coda', 'coda_energy', 'transverse_direct', 'transverse_after',
                     'transverse_coda', 'pattern_direct', 'pattern_after', 'pattern_coda')


def spectrum(omega, record):
    """記録 record の震源の時間関数のスペクトル（角周波数ごとの重み）．"""
    if record != 'all':
        return data.band_weight(omega, record)
    w = np.real(omega)
    rise = np.sin(np.pi / 2 * np.clip((w - RISE[0]) / (RISE[1] - RISE[0]), 0, 1)) ** 2
    return (w / PEAK) ** 2 * np.exp(1 - (w / PEAK) ** 2) * rise


def waves(case, seed, record, source='couple'):
    """配置 1 つの速度の解析信号．(時刻, 散乱体のない場合, 散乱体のある場合, 観測点の方位, 円の番号)．波の形は (成分, 観測点, 時刻)．"""
    d = np.load(data.FOLDER / f'{case}_{seed}.npz')
    k = list(data.SOURCES).index(source)
    weight = spectrum(d['omega'], record)
    used = weight > 0
    delay = DELAY if record == 'all' else data.delay_of(record)
    when = np.arange(0.0, data.WINDOW - 8.0, STEPS[record])
    plain = data.signal(d['incident'][used, k], d['omega'][used], weight[used], when, delay)
    total = plain + data.signal(d['scattered'][used, k], d['omega'][used], weight[used], when, delay)
    return np.round(when - delay, 9), plain, total, np.arctan2(d['z'], d['x']), d['ring']


def components(wave, angle):
    """波（成分, 観測点, 時刻）を，震源から見た動径成分と接線成分に分ける．"""
    return {'radial': wave[0] * np.cos(angle)[:, None] + wave[1] * np.sin(angle)[:, None],
            'transverse': -wave[0] * np.sin(angle)[:, None] + wave[1] * np.cos(angle)[:, None]}


def inside(time, first, last):
    """時刻が first から last までの範囲にあるか（両端を含む．丸めの誤差で端の点が出入りしないようにする）．"""
    return (time > first - 1e-6) & (time < last + 1e-6)


@functools.lru_cache(maxsize=None)
def envelopes(case, record, source='couple'):
    """観測点の円ごとの包絡線．速度の 2 成分の解析信号の絶対値の 2 乗の和を，円周上で平均したもの．

    戻り値の辞書（包絡線は，配置の平均の，散乱体のない場合の最大値 top で割ってある）：
      time        震源の波形の中心からの時刻
      seeds       使った配置の番号
      top         散乱体のない場合の包絡線（配置の平均）の最大値．円ごと
      plain, mean 散乱体のない場合と，ある場合の包絡線（配置の平均）．形は (円, 時刻)
      each_plain, each    配置ごとの包絡線．形は (配置, 円, 時刻)
      scattered   配置ごとの，散乱波のエネルギー ÷ 散乱体のない波のエネルギー（時刻 CODA[1] まで）．形は (配置, 円)
    """
    seeds, quiet, shaken, scattered = [], [], [], []
    for seed in data.SEEDS:
        if not (data.FOLDER / f'{case}_{seed}.npz').exists():
            continue
        time, plain, total, angle, where = waves(case, seed, record, source)
        rings = [where == i for i in range(len(data.RINGS))]
        weights = [data._ring_weights(angle[ring]) for ring in rings]
        square = lambda wave: np.array([w @ (np.abs(wave[:, ring]) ** 2).sum(0) for ring, w in zip(rings, weights)])
        until = inside(time, -np.inf, CODA[1])
        quiet.append(square(plain))
        shaken.append(square(total))
        scattered.append(square(total - plain)[:, until].sum(1) / quiet[-1][:, until].sum(1))
        seeds.append(seed)
    if not seeds:
        raise FileNotFoundError(f'{case} の合成波形がありません（validation/results/envelopes）')
    quiet, shaken = np.array(quiet), np.array(shaken)
    top = quiet.mean(0).max(1)
    return dict(time=time, seeds=tuple(seeds), top=top, plain=quiet.mean(0) / top[:, None], mean=shaken.mean(0) / top[:, None],
                each_plain=quiet / top[:, None], each=shaken / top[:, None], scattered=np.array(scattered))


def measures(time, energy, plain, early):
    """包絡線 energy（1 つの円）から読んだ量の辞書．plain は散乱体のない場合の包絡線，early は直達波の直後の範囲（山からの時間）．"""
    top = time[np.argmax(plain)]
    after, late = inside(time, top + early[0], top + early[1]), inside(time, *CODA)
    slope = np.polyfit(time[late], np.log(energy[late]), 1)[0]
    return dict(peak=float(energy.max() / plain.max()), delay=float(time[np.argmax(energy)] - top),
                early=float(energy[after].mean() / plain.max()), coda=float(energy[late].mean() / plain.max()),
                decay=float(-1 / slope) if slope < 0 else float('inf'))


@functools.lru_cache(maxsize=None)
def emitted(case, band, source):
    """帯域ごとの記録の (震源の波形の長さ, unit)．unit は，散乱体のない場合の包絡線の最大値を，エネルギー密度 ÷ 震源が出した
    エネルギーで表したもの（円ごと）．震源の波形の長さは，エネルギーが最大の半分を超えている時間（validation.two_stage.duration）．"""
    d = data.observed(case, band, source)
    return two_stage.duration(one_stage.main_pulse(d)), d['homogeneous'].max(1)


def read_off(case, record, source):
    """(配置の平均の包絡線から読んだ量, 配置ごとの量, 包絡線)．量は円ごとに並べる．"""
    e = envelopes(case, record, source)
    if record == 'all':
        early, unit = EARLY, np.full(len(data.RINGS), np.nan)
    else:
        length, unit = emitted(case, record, source)
        early = (EARLY_BAND[0] * length, EARLY_BAND[1] * length)
    rings = range(len(data.RINGS))
    mean = [dict(measures(e['time'], e['mean'][i], e['plain'][i], early), scattered=float(e['scattered'][:, i].mean()),
                 unit=float(unit[i])) for i in rings]
    each = [[dict(measures(e['time'], e['each'][s, i], e['each_plain'][s, i], early), scattered=float(e['scattered'][s, i]))
             for s in range(len(e['seeds']))] for i in rings]
    return mean, each, e


def spread(values):
    """配置ごとの値の標準誤差．減り方が測れない配置（増えている）があれば nan．"""
    values = np.array(values, float)
    return float(values.std(ddof=1) / np.sqrt(len(values))) if np.isfinite(values).all() else float('nan')


def smooth(values, step):
    """幅 SMOOTH の移動平均．step は時刻の刻み．"""
    width = int(round(SMOOTH / step)) | 1
    return np.convolve(values, np.ones(width) / width, mode='same')


def shape_spread(e, ring):
    """包絡線の形のばらつき．配置 1 つの包絡線 ÷ 配置の平均（どちらも移動平均）の対数の，時刻についての 2 乗平均の平方根．

    時刻の範囲は，散乱体のない場合の山の時刻から CODA[1] まで．戻り値は配置ごとの値．
    """
    time = e['time']
    step = time[1] - time[0]
    used = inside(time, time[np.argmax(e['plain'][ring])], CODA[1])
    mean = smooth(e['mean'][ring], step)[used]
    return [float(np.sqrt(np.mean(np.log(smooth(one[ring], step)[used] / mean) ** 2))) for one in e['each']]


def layout_rows():
    """配置ごとの量の表．媒質，震源，記録，円，配置ごとに，包絡線から読んだ量と，包絡線の形のばらつき（shape）．"""
    found = []
    for source in SOURCES:
        for record in RECORDS:
            for case in MEDIA:
                _, each, e = read_off(case, record, source)
                for i, radius in enumerate(data.RINGS):
                    for seed, one, shape in zip(e['seeds'], each[i], shape_spread(e, i)):
                        found.append(dict(case=case, source=source, record=record, radius=f'{radius:g}', seed=seed,
                                          **{key: f'{one[key]:.6g}' for key in QUANTITIES}, shape=f'{shape:.6g}'))
    return found


def rows():
    """表の行．媒質，震源，記録，円ごとの量と，その標準誤差．"""
    found = []
    for source in SOURCES:
        for record in RECORDS:
            for case in MEDIA:
                mean, each, _ = read_off(case, record, source)
                for i, radius in enumerate(data.RINGS):
                    row = dict(case=case, source=source, record=record, radius=f'{radius:g}', layouts=len(each[i]),
                               unit=f"{mean[i]['unit']:.6e}")
                    for key in QUANTITIES:
                        row[key] = f'{mean[i][key]:.6g}'
                        row[f'{key}_error'] = f'{spread([one[key] for one in each[i]]):.4g}'
                    found.append(row)
    return found


def ratio_rows():
    """比の表．配置 6 通りの平均の包絡線から読んだ量の比と，配置ごとの比から求めた標準誤差，配置ごとの比の範囲．

    kind = 'medium'        ：その媒質 ÷ 空のクラック（同じ震源，記録，円）．同じ番号の配置どうしで比を取る．
                             クラックの 3 通りは，同じ番号の配置でクラックの位置と向きが同じである．
    kind = 'band'          ：コーダの大きさの，高い帯域 ÷ 低い帯域（同じ媒質，震源，円）．散乱体のない場合の最大値を 1 とした値の比．
    kind = 'band_emitted'  ：同じ比を，震源が出したエネルギーあたりの値で取ったもの（unit を掛けた値の比）．
    """
    seen = {(case, record, source): read_off(case, record, source)[:2]
            for case in MEDIA for record in RECORDS for source in SOURCES}
    low, high = list(data.BANDS)[0], list(data.BANDS)[-1]

    def row(kind, case, source, record, radius, key, top, bottom, ring, factor=1.0):
        each = factor * np.array([b[key] / a[key] for a, b in zip(bottom[1][ring], top[1][ring])])
        return dict(kind=kind, case=case, source=source, record=record, radius=f'{radius:g}', quantity=key,
                    ratio=f'{factor * top[0][ring][key] / bottom[0][ring][key]:.6g}', error=f'{spread(each):.4g}',
                    lowest=f'{each.min():.6g}', highest=f'{each.max():.6g}')

    found = []
    for source in SOURCES:
        for ring, radius in enumerate(data.RINGS):
            for case in MEDIA[1:]:
                for record in RECORDS:
                    for key in ('peak', 'early', 'coda', 'scattered'):
                        found.append(row('medium', case, source, record, radius, key, seen[case, record, source],
                                         seen[MEDIA[0], record, source], ring))
            for case in MEDIA:
                top, bottom = seen[case, high, source], seen[case, low, source]
                found.append(row('band', case, source, f'{high}/{low}', radius, 'coda', top, bottom, ring))
                found.append(row('band_emitted', case, source, f'{high}/{low}', radius, 'coda', top, bottom, ring,
                                 top[0][ring]['unit'] / bottom[0][ring]['unit']))
    return found


def direct_amplitudes(case, seed, record, kind, ring=RING):
    """断層型の震源で kind（'P' か 'S'）の波が強く出る方位の観測点での，直達波の振幅 ÷ 散乱体のない場合の最大振幅．

    戻り値は {方位（度，整数に丸める）: 値}．P波は動径成分，S波は接線成分で見る．その成分の包絡線の，散乱体のない場合の山から
    震源の波形の長さ（散乱体のない場合のエネルギーが最大の半分を超えている時間）以内での最大値を，直達波の振幅とする．
    """
    time, plain, total, angle, where = waves(case, seed, record)
    strength, part = PARTS[kind]
    quiet, wave = components(plain, angle)[part], components(total, angle)[part]
    found = {}
    for p in np.where((where == ring) & (strength(angle) > LOBE))[0]:
        size = np.abs(quiet[p])
        reach = (size ** 2 > size.max() ** 2 / 2).sum() * STEPS[record]
        near = np.abs(time - time[np.argmax(size)]) <= reach
        found[int(round(np.degrees(angle[p]) % 360))] = float(np.abs(wave[p])[near].max() / size.max())
    return found


@functools.lru_cache(maxsize=None)
def representative(kind, seed=SEED, ring=RING, records=('all',)):
    """波形の図に使う観測点の方位（度）．直達波の振幅が，5 つの媒質と records の記録で，円周上の中央値に最も近い点．

    中央値からのずれは，振幅の比の対数の絶対値の和で測る．5 つの媒質に共通の観測点から選ぶ．
    """
    seen = {(case, record): direct_amplitudes(case, seed, record, kind, ring) for case in MEDIA for record in records}
    shared = set.intersection(*(set(values) for values in seen.values()))
    cost = {angle: sum(abs(np.log(values[angle] / np.median(list(values.values())))) for values in seen.values())
            for angle in shared}
    return min(cost, key=cost.get), seen


def receiver_rows(seed=SEED, ring=RING):
    """波形の図に使う観測点 A，B の表．媒質ごとに，その点の直達波の振幅 ÷ 散乱体のない場合と，同じ向きの観測点での分布．"""
    found = []
    for kind, name in (('P', 'A'), ('S', 'B')):
        chosen, seen = representative(kind, seed, ring)
        for (case, _), values in seen.items():
            amplitude = np.array(list(values.values()))
            low, middle, high = np.percentile(amplitude, [16, 50, 84])
            found.append(dict(receiver=name, wave=kind, component=PARTS[kind][1], azimuth=chosen, case=case,
                              count=len(amplitude), amplitude=f'{values[chosen]:.6g}', median=f'{middle:.6g}',
                              low=f'{low:.6g}', high=f'{high:.6g}', smallest=f'{amplitude.min():.6g}',
                              largest=f'{amplitude.max():.6g}'))
    return found


def receivers(seed=SEED, ring=RING):
    radius, parts = list(data.RINGS)[ring], {'radial': '動径成分', 'transverse': '接線成分'}
    found = receiver_rows(seed, ring)
    for name in ('A', 'B'):
        mine = [r for r in found if r['receiver'] == name]
        print(f"配置 {seed}，距離 {radius:g}，全帯域，断層型の震源の{parts[mine[0]['component']]}．{mine[0]['wave']}波が強く出る方位の"
              '観測点での，直達波の振幅 ÷ 散乱体のない場合')
        for r in mine:
            print(f"  {r['case']:12s} 観測点 {r['count']}：中央値 {float(r['median']):.2f}，16–84% の範囲 "
                  f"{float(r['low']):.2f}–{float(r['high']):.2f}，最小 {float(r['smallest']):.2f}，最大 {float(r['largest']):.2f}，"
                  f"図に使う観測点 {name}（方位 {r['azimuth']}°）{float(r['amplitude']):.2f}")


def layouts(source='couple', ring=RING):
    """配置ごとの値のばらつき．配置 1 つの値 ÷ 配置 6 通りの平均の，最小と最大．"""
    radius = f'{list(data.RINGS)[ring]:g}'
    found = [r for r in layout_rows() if (r['source'], r['radius']) == (source, radius)]
    print(f'震源 {source}，距離 {radius}．配置 1 つの値 ÷ 配置の平均（最小–最大）と，包絡線の形のばらつき（配置の平均，最大）')
    for record in RECORDS:
        print(f'  記録 {record}')
        for case in MEDIA:
            mine = [r for r in found if (r['case'], r['record']) == (case, record)]
            parts = []
            for key in ('peak', 'early', 'coda', 'scattered'):
                values = np.array([float(r[key]) for r in mine])
                parts.append(f'{key} {values.min() / values.mean():.2f}–{values.max() / values.mean():.2f}')
            shape = np.array([float(r['shape']) for r in mine])
            print(f"    {case:12s}" + '，'.join(parts) + f'，shape {shape.mean():.3f}（最大 {shape.max():.3f}）')


def figure_waves(seed=SEED, ring=RING):
    """図に使う波形．観測点 A（P波が強く出る方位）と B（S波が強く出る方位）の，速度の動径成分と接線成分（全帯域，配置 seed）．

    戻り値は ({観測点の名前: 方位}, {列の名前: 値})．列は time と，'媒質_観測点_成分'（媒質の none は散乱体のない場合）．
    振幅は，散乱体のない場合の包絡線の最大値の平方根を 1 とする．
    """
    spots = {'A': representative('P', seed, ring)[0], 'B': representative('S', seed, ring)[0]}
    scale = np.sqrt(envelopes(MEDIA[0], 'all')['top'][ring])
    columns = {}
    for case in ('none',) + MEDIA:
        time, plain, total, angle, where = waves(MEDIA[0] if case == 'none' else case, seed, 'all')
        on = np.where(where == ring)[0]
        for name, azimuth in spots.items():
            p = on[np.argmin(np.abs(np.angle(np.exp(1j * (angle[on] - np.radians(azimuth))))))]
            for part, wave in components((plain if case == 'none' else total)[:, [p]], angle[[p]]).items():
                columns[f'{case}_{name}_{part}'] = wave[0].real / scale
    keep = inside(time, 0.0, SHOWN)
    return spots, {'time': time[keep], **{key: values[keep] for key, values in columns.items()}}


def figure_envelopes(ring=RING, source='couple'):
    """図に使う包絡線（散乱体のない場合の最大値を 1 とする）．記録のない時刻は nan．

    列は time と，'媒質_記録'（配置の平均．媒質の none は散乱体のない場合），'媒質_all_配置の番号'（全帯域の，配置ごとの包絡線）．
    """
    when = np.round(np.arange(0.0, SHOWN + SHOWN_STEP / 2, SHOWN_STEP), 9)
    columns = {'time': when}
    resample = lambda e, values: np.interp(when, e['time'], values, left=np.nan, right=np.nan)
    for record in RECORDS:
        e = envelopes(MEDIA[0], record, source)
        columns[f'none_{record}'] = resample(e, e['plain'][ring])
        for case in MEDIA:
            e = envelopes(case, record, source)
            columns[f'{case}_{record}'] = resample(e, e['mean'][ring])
    for case in MEDIA:
        e = envelopes(case, 'all', source)
        for s, seed in enumerate(e['seeds']):
            columns[f'{case}_all_{seed}'] = resample(e, e['each'][s, ring])
    return columns


def computed(case):
    """その媒質で波形を計算してある震源の種類（KINDS の順）．ランダム媒質には，力の震源の波形がない．"""
    return KINDS if case in CRACKED else tuple(kind for kind in KINDS if kind in SOURCES)


def mixture(source='force', parts=('explosion', 'couple')):
    """震源 source の包絡線（出したエネルギーあたり）を，parts の 2 つの震源の包絡線の和で表すときの重み．

    円周で平均した包絡線が，出したエネルギーのうち P波の分と S波の分だけで決まるなら，P波の割合 p の震源の包絡線は，割合
    p1，p2 の震源の包絡線の重みつきの和になる．重みは w1 + w2 = 1，w1 p1 + w2 p2 = p で決まる．
    """
    p, (p1, p2) = data.P_SHARE[source], (data.P_SHARE[name] for name in parts)
    first = (p - p2) / (p1 - p2)
    return first, 1 - first


@functools.lru_cache(maxsize=None)
def radiated(record, source):
    """(震源が散乱体のない母岩の中で出すエネルギー, そのうち P波の割合)．エネルギーは，密度と 1/2 を除いた値．

    散乱体のない場合の波を，いちばん外の円で積分する：円周 × ∫ (P波速度 × 動径成分の 2 乗 + S波速度 × 接線成分の 2 乗) dt．
    外の円は遠方にあるので，動径成分がほぼ P波，接線成分がほぼ S波である．包絡線（速度の 2 乗）をこの値で割ると，出した
    エネルギーあたりの値になり，震源の種類が違っても比べられる．
    """
    time, plain, _, angle, where = waves(MEDIA[0], data.SEEDS[0], record, source)
    far = len(data.RINGS) - 1
    ring = where == far
    parts = components(plain[:, ring], angle[ring])
    weights = data._ring_weights(angle[ring])
    flow = [speed * float(weights @ (np.abs(parts[name]) ** 2).sum(1))
            for speed, name in ((UNIT.vp, 'radial'), (UNIT.vs, 'transverse'))]
    return 2 * np.pi * list(data.RINGS)[far] * sum(flow) * float(time[1] - time[0]), flow[0] / sum(flow)


@functools.lru_cache(maxsize=None)
def partition(case, source, record='all'):
    """円周で平均したエネルギーを動径成分と接線成分に分けたものと，方位の調和成分．どれも，出したエネルギーあたりの値．

    戻り値の辞書（形は (配置, 円, 時刻)．plain_ の付くものは，散乱体のない場合）：
      time, seeds
      radial, transverse      速度の動径成分，接線成分の解析信号の絶対値の 2 乗の，円周上の平均 ÷ radiated
      harmonic                2 成分の和に exp(-i n 方位) を掛けて円周上で平均したもの ÷ radiated（複素数．n = HARMONIC[source]）
    """
    energy = radiated(record, source)[0]
    names = ('radial', 'transverse', 'harmonic')
    found = {prefix + name: [] for prefix in ('', 'plain_') for name in names}
    seeds = []
    for seed in data.SEEDS:
        if not (data.FOLDER / f'{case}_{seed}.npz').exists():
            continue
        time, plain, total, angle, where = waves(case, seed, record, source)
        rings = [where == i for i in range(len(data.RINGS))]
        weights = [data._ring_weights(angle[ring]) for ring in rings]
        turn = np.exp(-1j * HARMONIC[source] * angle)
        for prefix, wave in (('plain_', plain), ('', total)):
            parts = {name: np.abs(values) ** 2 for name, values in components(wave, angle).items()}
            both = parts['radial'] + parts['transverse']
            for name in names[:2]:
                found[prefix + name].append([w @ parts[name][ring] for ring, w in zip(rings, weights)])
            found[prefix + 'harmonic'].append([(w * turn[ring]) @ both[ring] for ring, w in zip(rings, weights)])
        seeds.append(seed)
    if not seeds:
        raise FileNotFoundError(f'{case} の合成波形がありません（validation/results/envelopes）')
    return dict(time=time, seeds=tuple(seeds), **{key: np.array(values) / energy for key, values in found.items()})


def jackknife(values, statistic):
    """配置を 1 つずつ除いて求めた statistic の値から見積もった標準誤差．values の先頭の軸が配置．"""
    n = len(values)
    left = np.array([statistic(np.delete(values, i, axis=0)) for i in range(n)])
    return float(np.sqrt((n - 1) / n * ((left - left.mean()) ** 2).sum()))


def source_measures(case, source, ring=RING):
    """震源 source での，媒質 case の量（全帯域の記録，1 つの円）．(値の辞書, 標準誤差の辞書)．量の説明は冒頭にある．"""
    mean, each, e = read_off(case, 'all', source)
    p = partition(case, source)
    time = p['time']
    top = time[np.argmax(e['plain'][ring])]
    windows = {'direct': inside(time, top - DIRECT, top + DIRECT), 'after': inside(time, top + AFTER[0], top + AFTER[1]),
               'coda': inside(time, *CODA)}
    value = {key: mean[ring][key] for key in ('peak', 'delay', 'early', 'coda')}
    error = {key: spread([one[key] for one in each[ring]]) for key in value}
    for first in ('peak', 'early'):
        value[f'{first}_coda'] = value[first] / value['coda']
        error[f'{first}_coda'] = spread([one[first] / one['coda'] for one in each[ring]])
    both = p['radial'][:, ring] + p['transverse'][:, ring]                  # (配置, 時刻)
    level = both[:, windows['coda']].mean(1)
    value['coda_energy'], error['coda_energy'] = float(level.mean()), spread(level)
    size = lambda pair: abs(pair[:, 0].mean()) / pair[:, 1].real.mean()       # 調和成分の平均の絶対値 ÷ エネルギーの平均
    for name, used in windows.items():
        across, whole = p['transverse'][:, ring, used].sum(1), both[:, used].sum(1)
        value[f'transverse_{name}'], error[f'transverse_{name}'] = float(across.mean() / whole.mean()), spread(across / whole)
        pair = np.stack([p['harmonic'][:, ring, used].sum(1), whole.astype(complex)], axis=1)
        value[f'pattern_{name}'], error[f'pattern_{name}'] = float(size(pair)), jackknife(pair, size)
    used = windows['direct']
    quiet = (p['plain_radial'][:, ring] + p['plain_transverse'][:, ring])[:, used].sum(1)
    value['pattern_plain'] = float(abs(p['plain_harmonic'][:, ring, used].sum(1).mean()) / quiet.mean())
    return value, error


def source_rows():
    """震源の種類ごとの表の行．媒質，震源，円ごとの量と，その標準誤差（全帯域の記録）．"""
    found = []
    for source in KINDS:
        energy, share = radiated('all', source)
        for case in MEDIA:
            if source not in computed(case):
                continue
            for ring, radius in enumerate(data.RINGS):
                value, error = source_measures(case, source, ring)
                row = dict(case=case, source=source, radius=f'{radius:g}', layouts=len(partition(case, source)['seeds']),
                           p_share=f'{data.P_SHARE[source]:.4f}', p_share_measured=f'{share:.4f}', radiated=f'{energy:.6g}',
                           pattern_plain=f"{value['pattern_plain']:.4f}")
                for key in SOURCE_QUANTITIES:
                    row[key] = f'{value[key]:.6g}'
                    row[f'{key}_error'] = f'{error[key]:.4g}'
                found.append(row)
    return found


def coda_energy(case, source, record='all'):
    """配置ごとの，コーダ（時刻 CODA）の大きさ ÷ 震源が散乱体のない母岩の中で出すエネルギー．形は (配置, 円)．"""
    e = envelopes(case, record, source)
    return e['each'][:, :, inside(e['time'], *CODA)].mean(2) * e['top'][None, :] / radiated(record, source)[0]


def superposition(case, ring=RING):
    """力の震源の包絡線を，爆発と断層型の包絡線の重みつきの和（mixture）と比べる（全帯域の記録，出したエネルギーあたり）．

    戻り値は (時間帯ごとの {名前: (配置の平均どうしの比, 配置ごとの比の標準誤差)}, 形の違い)．時間帯は，direct が P波の到着の
    2 前から S波の到着の 4 あとまで，early がそのあと S波の到着の 12 あとまで，coda が時刻 CODA，whole が時刻 0 から CODA[1] まで．
    形の違いは，配置の平均の包絡線（幅 SMOOTH の移動平均）の対数の差の 2 乗平均の平方根で，力の震源の包絡線を，重みつきの和
    （sum），断層型だけ（couple），爆発だけ（explosion）と比べたもの．P波の到着から CODA[1] まで．
    """
    radius = list(data.RINGS)[ring]
    energy = {source: (lambda p: p['radial'][:, ring] + p['transverse'][:, ring])(partition(case, source)) for source in KINDS}
    time = partition(case, 'force')['time']
    first, second = mixture()
    made = first * energy['explosion'] + second * energy['couple']
    fast, slow = radius / UNIT.vp, radius / UNIT.vs
    spans = {'direct': (fast - 2.0, slow + EARLY[0]), 'early': (slow + EARLY[0], slow + EARLY[1]), 'coda': CODA,
             'whole': (0.0, CODA[1])}
    ratios = {}
    for name, span in spans.items():
        used = inside(time, *span)
        got, expected = energy['force'][:, used].sum(1), made[:, used].sum(1)
        ratios[name] = (float(got.mean() / expected.mean()), spread(got / expected))
    used, step = inside(time, fast, CODA[1]), time[1] - time[0]
    level = lambda values: smooth(values.mean(0), step)[used]
    apart = lambda other: float(np.sqrt(np.mean(np.log(level(energy['force']) / level(other)) ** 2)))
    return ratios, {'sum': apart(made), 'couple': apart(energy['couple']), 'explosion': apart(energy['explosion'])}


def source_ratio_rows():
    """震源の種類についての比の表．種類（kind）の説明は冒頭にある．"""
    def row(kind, case, source, record, radius, quantity, ratio, each=None, error=None):
        each = None if each is None else np.asarray(each, float)
        return dict(kind=kind, case=case, source=source, record=record, radius=f'{radius:g}', quantity=quantity,
                    ratio=f'{ratio:.6g}', error='' if each is None and error is None else f'{spread(each) if error is None else error:.4g}',
                    lowest='' if each is None else f'{each.min():.6g}', highest='' if each is None else f'{each.max():.6g}')

    found = []
    first, second = mixture()
    for record in RECORDS:
        for case in MEDIA:
            base = coda_energy(case, 'couple', record)
            for source in computed(case):
                if source == 'couple':
                    continue
                mine = coda_energy(case, source, record)
                for ring, radius in enumerate(data.RINGS):
                    found.append(row('source', case, source, record, radius, 'coda_energy', mine[:, ring].mean() / base[:, ring].mean(),
                                     mine[:, ring] / base[:, ring]))
            blast = coda_energy(case, 'explosion', record)
            for ring, radius in enumerate(data.RINGS):
                each = first * blast[:, ring] / base[:, ring] + second
                found.append(row('predicted', case, 'force', record, radius, 'coda_energy',
                                 first * blast[:, ring].mean() / base[:, ring].mean() + second, each))
        for source in KINDS:
            dry = read_off(MEDIA[0], record, source)
            for case in MEDIA[1:]:
                if source not in computed(case):
                    continue
                mine = read_off(case, record, source)
                for ring, radius in enumerate(data.RINGS):
                    for key in ('peak', 'coda'):
                        found.append(row('filling', case, source, record, radius, key, mine[0][ring][key] / dry[0][ring][key],
                                         [b[key] / a[key] for a, b in zip(dry[1][ring], mine[1][ring])]))
    low, high = list(data.BANDS)[0], list(data.BANDS)[-1]
    for case in MEDIA:
        for source in computed(case):
            top, bottom = coda_energy(case, source, high), coda_energy(case, source, low)
            for ring, radius in enumerate(data.RINGS):
                found.append(row('band', case, source, f'{high}/{low}', radius, 'coda_energy',
                                 top[:, ring].mean() / bottom[:, ring].mean(), top[:, ring] / bottom[:, ring]))
    for case in CRACKED:
        for ring, radius in enumerate(data.RINGS):
            ratios, apart = superposition(case, ring)
            for name, (ratio, error) in ratios.items():
                found.append(row('superposition', case, 'force', 'all', radius, name, ratio, error=error))
            for name, value in apart.items():
                found.append(row('shape', case, 'force', 'all', radius, name, value))
    return found


def main_amplitudes(case, seed, source, ring=RING):
    """震源 source の主な直達波（MAIN）が強く出る方位の観測点での，直達波の振幅 ÷ 散乱体のない場合の最大振幅．

    direct_amplitudes と同じ測り方を，震源の種類ごとに行う（全帯域の記録）．戻り値は {方位（度，整数に丸める）: 値}．
    """
    time, plain, total, angle, where = waves(case, seed, 'all', source)
    _, part, strength = MAIN[source]
    quiet, wave = components(plain, angle)[part], components(total, angle)[part]
    found = {}
    for p in np.where((where == ring) & (strength(angle) > LOBE))[0]:
        size = np.abs(quiet[p])
        reach = (size ** 2 > size.max() ** 2 / 2).sum() * STEPS['all']
        near = np.abs(time - time[np.argmax(size)]) <= reach
        found[int(round(np.degrees(angle[p]) % 360))] = float(np.abs(wave[p])[near].max() / size.max())
    return found


@functools.lru_cache(maxsize=None)
def source_receiver(source, seed=SEED, ring=RING):
    """震源 source の波形の図に使う観測点の方位（度）と，媒質ごとの直達波の振幅．representative と同じ選び方．"""
    seen = {case: main_amplitudes(case, seed, source, ring) for case in MEDIA if source in computed(case)}
    shared = set.intersection(*(set(values) for values in seen.values()))
    cost = {angle: sum(abs(np.log(values[angle] / np.median(list(values.values())))) for values in seen.values())
            for angle in shared}
    return min(cost, key=cost.get), seen


def source_receiver_rows(seed=SEED, ring=RING):
    """震源の種類ごとの，波形の図に使う観測点の表．"""
    found = []
    for source in KINDS:
        chosen, seen = source_receiver(source, seed, ring)
        for case, values in seen.items():
            amplitude = np.array(list(values.values()))
            low, middle, high = np.percentile(amplitude, [16, 50, 84])
            found.append(dict(source=source, wave=MAIN[source][0], component=MAIN[source][1], azimuth=chosen, case=case,
                              count=len(amplitude), amplitude=f'{values[chosen]:.6g}', median=f'{middle:.6g}', low=f'{low:.6g}',
                              high=f'{high:.6g}'))
    return found


def figure_source_waves(seed=SEED, ring=RING):
    """図に使う波形．震源の種類ごとに，主な直達波が強く出る方位の観測点 1 つでの，その成分の速度（全帯域，配置 seed）．

    列は time と，'媒質_震源'（媒質の none は散乱体のない場合）．振幅は，その震源の，散乱体のない場合の包絡線の最大値の
    平方根を 1 とする．ランダム媒質には力の震源の波形がないので，その列はない．
    """
    columns = {}
    for source in KINDS:
        azimuth = source_receiver(source, seed, ring)[0]
        scale = np.sqrt(envelopes(MEDIA[0], 'all', source)['top'][ring])
        for case in ('none',) + MEDIA:
            if case != 'none' and source not in computed(case):
                continue
            time, plain, total, angle, where = waves(MEDIA[0] if case == 'none' else case, seed, 'all', source)
            on = np.where(where == ring)[0]
            p = on[np.argmin(np.abs(np.angle(np.exp(1j * (angle[on] - np.radians(azimuth))))))]
            wave = components((plain if case == 'none' else total)[:, [p]], angle[[p]])[MAIN[source][1]]
            columns[f'{case}_{source}'] = wave[0].real / scale
    keep = inside(time, 0.0, SHOWN)
    return {'time': time[keep], **{key: values[keep] for key, values in columns.items()}}


def figure_source_envelopes(ring=RING):
    """図に使う包絡線（全帯域，円周上の観測点と配置の平均）．列は time と，次のもの．媒質の none は散乱体のない場合．

      '媒質_震源'          その震源の，散乱体のない場合の最大値を 1 とした包絡線
      '媒質_震源_energy'   出したエネルギーあたりの包絡線．断層型の震源の，散乱体のない場合の最大値を 1 とする
      '媒質_sum_energy'    爆発と断層型の包絡線の重みつきの和（mixture）．力の震源の包絡線にあたる
    """
    when = np.round(np.arange(0.0, SHOWN + SHOWN_STEP / 2, SHOWN_STEP), 9)
    columns = {'time': when}
    unit = envelopes(MEDIA[0], 'all', 'couple')['top'][ring] / radiated('all', 'couple')[0]
    first, second = mixture()
    for source in KINDS:
        factor = envelopes(MEDIA[0], 'all', source)['top'][ring] / radiated('all', source)[0] / unit
        for case in ('none',) + MEDIA:
            if case != 'none' and source not in computed(case):
                continue
            e = envelopes(MEDIA[0] if case == 'none' else case, 'all', source)
            values = np.interp(when, e['time'], (e['plain'] if case == 'none' else e['mean'])[ring])
            columns[f'{case}_{source}'] = values
            columns[f'{case}_{source}_energy'] = factor * values
    for case in ('none',) + MEDIA:
        columns[f'{case}_sum_energy'] = first * columns[f'{case}_explosion_energy'] + second * columns[f'{case}_couple_energy']
    return columns


def theory_rows():
    """クラックの理論による平均自由行程．帯域の中で，出したエネルギーの配分に合わせて平均した値．

    validation.two_stage.theory と同じ計算を，ガス入りを含む 3 通りの中身で行う．
    """
    found = []
    for case in CRACKED:
        for band in data.BANDS:
            d = data.observed(case, band, 'couple')
            omega = np.interp((np.arange(5) + 0.5) / 5, np.cumsum(d['spectrum']), d['omega'])
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                e = energy_transport(UNIT, Family(d['density'], data.LENGTH, data.FILLINGS[case]), omega / (2 * np.pi))
            path = lambda lengths: 1 / np.mean(1 / lengths)                # 散乱係数を平均する
            found.append(dict(case=case, band=band, omega=f'{omega.mean():.4f}', density=f"{d['density']:.5f}",
                              free_S=f'{path(e.S.mean_free_path):.4f}', transport_S=f'{path(e.S.transport_mean_free_path):.4f}',
                              free_P=f'{path(e.P.mean_free_path):.4f}', transport_P=f'{path(e.P.transport_mean_free_path):.4f}',
                              velocity_S=f'{e.S.velocity.mean():.5f}', velocity_P=f'{e.P.velocity.mean():.5f}'))
    return found


def _accuracy(task):
    """境界積分法の確認の 1 つ分．task は (中身, 配置, 周波数の番号)．

    balance     エネルギーの釣り合い．実数の周波数で平面波（P波と S波）を入れ，(遠くへ出ていく散乱波のエネルギー + 中身が
                吸収したエネルギー) ÷ 入射波から失われたエネルギーを求める．母岩に吸収がないので，1 になるはずである
    difference  保存した周波数（複素数）で，面のずれの展開の項数を増やして解き直し，観測点での散乱波を，保存したものと比べる．
                差の 2 乗和 ÷ 保存した散乱波の 2 乗和の平方根（爆発と断層型の震源，全部の観測点と成分）
    """
    case, seed, index = task
    saved = np.load(data.FOLDER / f'{case}_{seed}.npz')
    cracks, omega = data.layout(case, seed), saved['omega'][index]
    field = CrackSystem(UNIT, cracks, omega=float(omega.real)).solve([PlaneWave('P', 20.0), PlaneWave('S', -35.0)])
    balance = [field.cross_sections(k) for k in (0, 1)]
    system = CrackSystem(UNIT, cracks, omega=omega, **FINER)
    fine = system.solve(list(data.SOURCES.values())).scattered(saved['x'], saved['z'])
    used = [list(data.SOURCES).index(source) for source in SOURCES]
    kept = saved['scattered'][index][used]
    difference = np.sqrt((np.abs(fine[used] - kept) ** 2).sum() / (np.abs(kept) ** 2).sum())
    return dict(case=case, seed=seed, omega=f'{omega.real:.4f}', cracks=len(cracks), unknowns=field.system.size,
                unknowns_finer=system.size,
                **{f'balance_{name}': f"{(e['scattered'] + e['absorbed']) / e['removed']:.8f}" for name, e in zip('PS', balance)},
                **{f'absorbed_{name}': f"{e['absorbed'] / e['removed']:.2e}" for name, e in zip('PS', balance)},
                difference=f'{difference:.3e}')


def accuracy(workers=3, seed=SEED):
    found = run_many(_accuracy, [(case, seed, index) for case in CRACKED for index in CHECKED], workers)
    write(ACCURACY, found)
    print(f'境界積分法の確認（配置 {seed}）．エネルギーの釣り合い（P波，S波の平面波）と，展開の項数を増やした解との差')
    for r in found:
        print(f"  {r['case']:8s}ka = {float(r['omega']):.2f}：未知数 {r['unknowns']} 個，釣り合い {r['balance_P']}，{r['balance_S']}，"
              f"未知数 {r['unknowns_finer']} 個の解との差 {100 * float(r['difference']):.3g}%")


def write(path, found):
    RESULTS.mkdir(exist_ok=True)
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(found[0]))
        writer.writeheader()
        writer.writerows(found)
    print(f'{path.relative_to(Path(__file__).parent.parent)} に {len(found)} 行')


def write_columns(path, columns, digits):
    """列ごとの値の辞書を CSV に書く．nan は空欄にする．"""
    names = list(columns)
    shown = lambda value: '' if np.isnan(value) else f'{value:.{digits}g}'
    with open(path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(names)
        writer.writerows([shown(value) for value in line] for line in zip(*(columns[name] for name in names)))
    print(f'{path.relative_to(Path(__file__).parent.parent)} に {len(columns[names[0]])} 行，{len(names)} 列')


def theory():
    found = theory_rows()
    write(THEORY, found)
    print(f"クラックの理論による平均自由行程（密度 {found[0]['density']}，帯域の中の平均）．低い，中，高い帯域")
    for key, name in (('free_S', 'S波'), ('transport_S', 'S波（輸送）'), ('free_P', 'P波'), ('transport_P', 'P波（輸送）')):
        print(f'  {name}')
        for case in CRACKED:
            print(f'    {case:8s}' + '  '.join(f'{float(r[key]):7.2f}' for r in found if r['case'] == case))
    for key, name in (('free_S', 'S波'), ('transport_S', 'S波（輸送）')):
        print(f'  {name}の平均自由行程の比（空 ÷ その中身）と，その 2 乗')
        for case in CRACKED[1:]:
            ratio = [float(a[key]) / float(b[key]) for a, b in zip((r for r in found if r['case'] == CRACKED[0]),
                                                                   (r for r in found if r['case'] == case))]
            print(f'    {case:8s}' + '  '.join(f'{value:5.2f}（{value ** 2:.2f}）' for value in ratio))


def sources(ring=RING):
    found, ratios = source_rows(), source_ratio_rows()
    write(SOURCE_TABLE, found)
    write(SOURCE_RATIOS, ratios)
    write(SOURCE_RECEIVERS, source_receiver_rows())
    write_columns(SOURCE_WAVEFORMS, figure_source_waves(), 5)
    write_columns(SOURCE_ENVELOPES, figure_source_envelopes(), 5)
    radius = f'{list(data.RINGS)[ring]:g}'
    print('波形の図に使う観測点の方位：' + '，'.join(f'{source} {source_receiver(source)[0]}°' for source in KINDS))
    print('出すエネルギーのうち P波の割合（遠方の解，外の円の流れから測った値）：'
          + '，'.join(f"{source} {data.P_SHARE[source]:.3f}，{radiated('all', source)[1]:.3f}" for source in KINDS))
    names = (('peak', 1, '山の大きさ（散乱体なしを 1 とする）'), ('delay', 1, '山の遅れ'), ('peak_coda', 1, '山 ÷ コーダ'),
             ('early_coda', 1, '直達波の直後 ÷ コーダ'),
             ('coda_energy', 1000, 'コーダ ÷ 出したエネルギー × 1000'), ('transverse_direct', 1, '接線成分の割合（直達波の時間帯）'),
             ('transverse_coda', 1, '接線成分の割合（コーダ）'), ('pattern_direct', 1, '方位依存（直達波の時間帯）'),
             ('pattern_after', 1, '方位依存（直達波の 2–6 あと）'), ('pattern_coda', 1, '方位依存（コーダ）'))
    print(f'\n距離 {radius}，全帯域．値は 爆発，力，断層型 の順（かっこ内は標準誤差．ランダム媒質に力の震源の波形はない）')
    for key, scale, name in names:
        print(f'  {name}')
        for case in MEDIA:
            cells = []
            for source in KINDS:
                r = next((r for r in found if (r['case'], r['source'], r['radius']) == (case, source, radius)), None)
                cells.append('       —       ' if r is None else f"{scale * float(r[key]):7.3g}（{scale * float(r[key + '_error']):.2g}）")
            print(f'    {case:12s}' + '  '.join(cells))
    pick = lambda **want: [r for r in ratios if all(r[key] == value for key, value in want.items())]
    shown = lambda r: f"{float(r['ratio']):.3f}（{float(r['error']):.2g}）"
    print(f'\nコーダ ÷ 出したエネルギー の，その震源 ÷ 断層型．値は距離 {" ，".join(f"{r:g}" for r in data.RINGS)} の順')
    for record in RECORDS:
        print(f'  記録 {record}')
        for case in MEDIA:
            for source in computed(case)[:-1]:
                print(f'    {case:12s}{source:10s}' + '  '.join(shown(r) for r in pick(kind='source', case=case, source=source, record=record)))
            print(f'    {case:12s}{"force(見積)":10s}' + '  '.join(shown(r) for r in pick(kind='predicted', case=case, record=record)))
    print(f'\nコーダ ÷ 出したエネルギー の，高い帯域 ÷ 低い帯域（距離 {radius}）．値は 爆発，力，断層型 の順')
    for case in MEDIA:
        print(f'    {case:12s}' + '  '.join(shown(r) for source in KINDS
                                            for r in pick(kind='band', case=case, source=source, radius=radius)))
    print(f'\nその媒質 ÷ 空のクラック（距離 {radius}）．値は 全帯域，低い，中，高い帯域 の順')
    for key, name in (('coda', 'コーダ'), ('peak', '山の大きさ')):
        print(f'  {name}')
        for source in KINDS:
            for case in MEDIA[1:]:
                mine = pick(kind='filling', case=case, source=source, radius=radius, quantity=key)
                if mine:
                    print(f'    {source:10s}{case:12s}' + '  '.join(shown(r) for r in mine))
    print('\n力の震源の包絡線 ÷（爆発と断層型の重みつきの和．重み ' + '，'.join(f'{w:.4f}' for w in mixture()) + '）')
    for case in CRACKED:
        for radius_ in data.RINGS:
            mine = pick(kind='superposition', case=case, radius=f'{radius_:g}')
            apart = {r['quantity']: float(r['ratio']) for r in pick(kind='shape', case=case, radius=f'{radius_:g}')}
            print(f'    {case:8s}距離 {radius_:2g}：' + '  '.join(f"{r['quantity']} {shown(r)}" for r in mine)
                  + f"  形の違い：和 {apart['sum']:.3f}，断層型だけ {apart['couple']:.3f}，爆発だけ {apart['explosion']:.3f}")


def table():
    found, ratios = rows(), ratio_rows()
    write(TABLE, found)
    write(RATIOS, ratios)
    write(LAYOUTS, layout_rows())
    write(RECEIVERS, receiver_rows())
    spots, traces = figure_waves()
    write_columns(WAVEFORMS, traces, 5)
    write_columns(ENVELOPES, figure_envelopes(), 5)
    print('波形の図に使う観測点の方位：' + '，'.join(f'{name} {azimuth}°' for name, azimuth in spots.items()))
    names = (('peak', 1, '最大値（散乱体なしを 1 とする）'), ('delay', 1, '最大になる時刻の遅れ'),
             ('early', 100, '直達波の直後 × 100'), ('coda', 100, 'コーダ × 100'), ('decay', 1, 'コーダが 1/e になる時間'),
             ('scattered', 1, '散乱波のエネルギー ÷ 散乱体のない波のエネルギー'))
    for source in SOURCES:
        for radius in data.RINGS:
            here = lambda r: (r['source'], r['radius']) == (source, f'{radius:g}')
            print(f'\n震源 {source}，距離 {radius:g}．値は 全帯域，低い，中，高い帯域（かっこ内は配置 6 通りからの標準誤差）')
            for key, scale, name in names:
                print(f'  {name}')
                for case in MEDIA:
                    picked = [next(r for r in found if here(r) and (r['case'], r['record']) == (case, record))
                              for record in RECORDS]
                    print(f'    {case:12s}' + '  '.join(f"{scale * float(r[key]):7.3g}（{scale * float(r[key + '_error']):.2g}）"
                                                         for r in picked))
            for key, _, name in names[:1] + names[2:4] + names[5:]:
                print(f'  {name}：その媒質 ÷ 空のクラック')
                for case in MEDIA[1:]:
                    picked = [next(r for r in ratios if here(r) and (r['kind'], r['case'], r['record'], r['quantity']) ==
                                   ('medium', case, record, key)) for record in RECORDS]
                    print(f'    {case:12s}' + '  '.join(f"{float(r['ratio']):7.3g}（{float(r['error']):.2g}）" for r in picked))
            for kind, name in (('band', '散乱体なしの最大値を 1 とした値'), ('band_emitted', '出したエネルギーあたりの値')):
                print(f'  コーダの比（高い帯域 ÷ 低い帯域．{name}）．かっこ内は標準誤差と，配置ごとの比の範囲')
                for case in MEDIA:
                    r = next(r for r in ratios if here(r) and (r['kind'], r['case']) == (kind, case))
                    print(f"    {case:12s}{float(r['ratio']):6.2f}（{float(r['error']):.2f}；"
                          f"{float(r['lowest']):.2f}–{float(r['highest']):.2f}）")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=('table', 'receivers', 'layouts', 'theory', 'accuracy', 'sources'))
    parser.add_argument('--workers', type=int, default=3, help='accuracy で同時に動かすプロセスの数')
    args = parser.parse_args()
    if args.command == 'accuracy':
        accuracy(args.workers)
    else:
        {'table': table, 'receivers': receivers, 'layouts': layouts, 'theory': theory, 'sources': sources}[args.command]()
