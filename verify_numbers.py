"""Recompute every headline statistic of the paper from the bundled JSON logs
and check it against the printed values. Run: python verify_numbers.py"""
import json, os, statistics as st, sys

ROOT = os.path.dirname(os.path.abspath(__file__))
V3 = os.path.join(ROOT, 'results', 'v3')
V2 = os.path.join(ROOT, 'results', 'v2')
tf3 = lambda f: json.load(open(os.path.join(V3, f + '.json')))['test_final']
tf2 = lambda f: json.load(open(os.path.join(V2, f + '.json')))['test_final']

fails = 0
def check(name, got, expect, tol=0.0015):
    global fails
    ok = abs(got - expect) <= tol
    if not ok: fails += 1
    print('[%s] %s: computed %.4f vs paper %.4f' % ('PASS' if ok else 'FAIL', name, got, expect))

S5 = [42, 43, 44, 45, 46]
S3 = [42, 43, 44]
def ms(files, key, which='v3'):
    tf = tf3 if which == 'v3' else tf2
    vals = [tf(f)[key] for f in files]
    return st.mean(vals), st.stdev(vals)

print('== Table 1 (30% ablation, five seeds) ==')
for name, key, exp in [('plain', 'plain', 0.574), ('freq-conf', 'freq', 0.569),
                       ('certainty-conf', 'entropy', 0.587), ('combo', 'combo', 0.596)]:
    m, _ = ms(['ssl30_%s_s%d' % (key, s) for s in S5], 'iou')
    check('tab1 %s IoU' % name, m, exp)
m, _ = ms(['cps_s%d' % s for s in S3], 'iou'); check('tab1 CPS IoU', m, 0.619)
check('tab1 CPS+freq IoU', tf3('cps_freq_s42')['iou'], 0.625, 0.001)

print('== retention ==')
combo, _ = ms(['ssl30_combo_s%d' % s for s in S5], 'iou')
sup100, _ = ms(['sup100_s%d' % s for s in S3], 'iou', 'v2')
check('retention', combo / sup100, 0.89, 0.01)

print('== few-shot (Table 3) ==')
m, s_ = ms(['fewshot10_c2983_s%d' % s for s in S3], 'iou'); check('pretrained IoU mean', m, 0.219); check('pretrained IoU std', s_, 0.069)
m, s_ = ms(['ssl10_freq_s%d' % s for s in S3], 'iou', 'v2'); check('scratch IoU mean', m, 0.066); check('scratch IoU std', s_, 0.046)

print('== paired deltas vs plain ==')
cb = [tf3('ssl30_combo_s%d' % s)['iou'] for s in S5]
pl = [tf3('ssl30_plain_s%d' % s)['iou'] for s in S5]
exp = [0.0443, 0.0260, 0.0342, 0.0140, -0.0086]
for i, (a, b) in enumerate(zip(cb, pl)):
    check('delta seed %d' % S5[i], a - b, exp[i], 0.002)

print('== budget analysis (800 epochs) ==')
en = [tf3('ssl30_entropy_s%d_long' % s)['iou'] for s in S3]
cm = [tf3('ssl30_combo_s%d_long' % s)['iou'] for s in S3]
check('certainty 800ep mean', st.mean(en), 0.619, 0.002)
check('combo 800ep mean', st.mean(cm), 0.611, 0.002)

print('== transfer (Table 4) ==')
d = json.load(open(os.path.join(V3, 'cross_nudt_combo_s43.json')))
check('NUDT IoU', d['iou'], 0.325, 0.002); check('NUDT Pd', d['pd'], 0.671, 0.002)
d = json.load(open(os.path.join(V3, 'cross_irstd1k_combo_s43.json')))
check('IRSTD-1k IoU', d['iou'], 0.336, 0.002); check('IRSTD-1k Pd', d['pd'], 0.824, 0.002)

print('== scaling points (clean pools) ==')
for pool, key, exp in [(256, 'c256', 0.209), (1056, 'c1056', 0.278), (2383, 'c2983', 0.288)]:
    check('pool %d' % pool, tf3('fewshot10_%s_s42' % key)['iou'], exp, 0.002)

print('== sensitivity ==')
for f, exp in [('sens_consistencyw_0.5', 0.559), ('sens_consistencyw_2.0', 0.568),
               ('sens_confthresh_0.3', 0.538), ('sens_confthresh_0.7', 0.581),
               ('sens_additiveconf', 0.550)]:
    check(f, tf3(f)['iou'], exp, 0.002)

print('== benchmark artifact ==')
d = json.load(open(os.path.join(V3, 'benchmark_log.json')))
check('GFLOPs', d['flops_G_256'], 3.43, 0.05); check('GPU FPS', d['gpu_fps'], 184, 2)
check('params (M)', d['params_M'], 1.111, 0.01)

print()
print('FAILED: %d' % fails if fails else 'ALL CHECKS PASSED')
sys.exit(1 if fails else 0)
