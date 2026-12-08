"""Rebuild papers/moe/ from arXiv metadata: true dates/titles, curated categories, noise to _triage/.
Usage: python tools/organize_papers.py [--apply]   (default is a dry run that prints the plan)"""
import json, os, re, shutil, sys, collections
ROOT = os.path.join(os.path.dirname(__file__), '..', 'papers', 'moe')
META = json.load(open(os.path.join(ROOT, '..', '.meta.json')))
CATS = ['01_foundations', '02_routing_and_balancing', '03_architectures_and_model_reports', '04_scaling_laws',
        '05_upcycling_growth_and_conversion', '06_training_stability_and_optimizers', '07_systems_and_inference',
        '08_compression_pruning_and_editing', '09_sparse_attention_and_hybrids', '10_surveys_and_analysis',
        '11_hf_handbook_references']
M = {'2611.10866': 8,  # curated assignments for the landmark papers (arXiv id -> category index)
 '1701.06538': 1, '2006.16668': 1, '2101.03961': 1, '2112.06905': 3, '2106.05974': 3, '2306.00008': 3,
 '2103.16716': 2, '2106.04426': 2, '2202.09368': 2, '2112.14397': 2, '2110.04260': 2, '2204.08396': 2, '2204.09179': 2,
 '2408.06793': 2, '2412.14711': 2, '2501.11873': 2, '2308.00951': 2, '2404.02258': 3,
 '2202.01169': 4, '2402.07871': 4, '2502.05172': 4, '2507.17702': 4, '2605.14200': 4,
 '2212.05055': 5, '2410.07524': 5, '2403.07816': 5, '2502.19261': 5,
 '2202.08906': 6, '2305.14705': 6, '2502.16982': 6, '2409.12136': 3,
 '2201.05596': 7, '2206.03382': 7, '2211.15841': 7, '2502.19811': 7, '2505.11432': 7,
 '2401.04088': 3, '2402.01739': 3, '2404.07413': 3, '2404.14219': 3, '2406.06563': 3, '2407.04153': 3, '2407.10671': 3,
 '2409.02060': 3, '2411.02265': 3, '2412.09764': 3, '2403.19887': 9, '2206.02770': 3,
 '2501.08313': 3, '2505.09388': 3, '2506.13585': 3, '2508.06471': 3, '2508.10925': 3, '2509.01322': 3,
 '2502.13189': 9, '2507.10524': 3, '2507.11181': 10, '2407.06204': 10,
}
DROP = re.compile(r'gaze|yolo|pansharp|csi-based|fault diagnosis|boiling|video|bev |segmentation|federated|graph|time series|time-series|'
                  r'knowledge graph|medical|remote sensing|robot|embodiment|gaussian splat|bounding box|weather|air-sea|tracking|'
                  r'implicit neural|einops|deferral|workflow|kernel optimization|gpu fabrics|wireless|fusion network|speech|audio|image|visual|multimodal|'
                  r'point cloud|3d |ocr|driving|molecul|protein|ecg|eeg|recommend|spiking|sam\b|vision', re.I)
KEEP = re.compile(r'mixture[- ]of[- ]experts|\bmoe\b|expert|sparse attention|router|routing|looped|linear attention', re.I)
CLS = [(8, r'prun|compress|quantiz|edit|skip|distill|safety|unlearn|inject'), (7, r'parallel|latency|inference|serving|kernel|offload|decod|system|accelerat|imbalance in data'),
       (2, r'rout|balanc|load|gate|specializ|affinity'), (4, r'scal|muP|leverage'), (9, r'attention|linear|looped|recurren'),
       (5, r'upcycl|growth|expansion|convert'), (6, r'stabil|optimi|muon|precision|swiglu'), (3, r'.')]
M.update({'2605.00604':2,'2605.29121':2,'2605.21100':7,'2605.29350':8,'2605.13997':8,'2605.06415':10,'2605.05607':7,'2605.00342':7,
 '2605.11255':3,'2604.27818':8,'2605.10933':3,'2605.18795':8,'2605.11689':4,'2605.17598':3,'2605.24681':3,'2605.27849':3,'2605.30876':3,
 '2606.01062':3,'2605.29135':7,'2605.06221':9,'2605.16839':9,'2605.12193':9,'2605.20670':9,'2605.08453':9,'2605.18865':9,'2605.10875':3,
 '2606.00761':6,'2605.08292':6,'2605.20813':9,'2607.20426':8})
M.update({'2507.20534': 3, '2506.05767': 3, '2507.19427': 3, '2503.05139': 3, '2510.22115': 3, '2505.07608': 3, '2412.15115': 3, '2405.17976': 3, '2312.07987': 3, '2411.16205': 3, '2404.15045': 3, '2210.05144': 3, '2212.08066': 3, '2205.12399': 3, '2112.10684': 3, '2401.15947': 3, '2510.26692': 9, '2405.16039': 9, '2505.06708': 9, '2401.04081': 9, '2402.01771': 9, '2405.03133': 2, '2306.03745': 2, '2106.03760': 2, '2304.03946': 7, '2308.12066': 7, '2205.10034': 7, '2303.06318': 7, '2303.06182': 7, '2401.08383': 7, '2410.19123': 7, '2406.18219': 10, '2402.14800': 8, '2310.01334': 8, '2404.05089': 8, '2312.09979': 8, '2303.01610': 6, '2404.05567': 6, '2408.13359': 6, '2305.12281': 5, '2303.14177': 5, '2404.02852': 4})  # second pass: landmark papers the first sweep missed
FORCE_DROP = {'2605.07039','2605.19997','2605.22779','2605.23080','2605.28084','2605.19279','2605.04712','2605.08322','2605.06112','2605.16690'}
plan = {}
for aid, m in META.items():
    t = m['title']; txt = t + ' ' + m['summary']
    if '11_hf_handbook_references' in (m['file'] or ''): c = 11
    elif aid in FORCE_DROP: c = None
    elif aid in M: c = M[aid]
    else:
        if m['published'] < '2025-01-01': c = None            # pre-2025 discoveries not curated: triage
        elif DROP.search(t) or not KEEP.search(txt) or not re.search(r'language model|\bllm|transformer|pre-?train', txt, re.I): c = None
        else:
            c = next(i for i, p in CLS if re.search(p, t, re.I))
    plan[aid] = c
if __name__ == '__main__':
    cnt = collections.Counter(CATS[c-1] if c is not None else '_triage' for c in plan.values()); print(cnt)
    if '--list' in sys.argv:
        for aid, c in sorted(plan.items(), key=lambda kv: (kv[1] is None, kv[1], META[kv[0]]['published'])):
            print(f"{'TRIAGE' if c is None else CATS[c-1][:2]} {META[aid]['published']} {aid} {META[aid]['title'][:90]}")

def short(t): return re.sub(r'[^A-Za-z0-9]+', '-', t.split(':')[0] if len(t.split(':')[0]) > 6 else t).strip('-')[:48]
def one_line(sm):
    sm = re.split(r'(?<=[a-z0-9\)])\. ', sm)[0]; return (sm[:197] + '...') if len(sm) > 200 else sm
if '--apply' in sys.argv:
    tmp = ROOT + '_new'; shutil.rmtree(tmp, ignore_errors=True)
    rows = []
    for aid, c in plan.items():
        m = META[aid]; sub = CATS[c-1] if c else '_triage'
        os.makedirs(f'{tmp}/{sub}', exist_ok=True)
        fn = f"{m['published'][:7]}_{aid}_{short(m['title'])}.pdf"
        shutil.copy2(m['file'], f'{tmp}/{sub}/{fn}')
        rows.append(dict(date=m['published'], arxiv_id=aid, title=m['title'], category=sub, file=f'{sub}/{fn}', summary=one_line(m['summary'])))
    rows.sort(key=lambda r: (r['category'], r['date']))
    json.dump(rows, open(f'{tmp}/index.json', 'w'), indent=1)
    out = ['# MoE paper library', '', f'{sum(r["category"]!="_triage" for r in rows)} curated papers (+ {sum(r["category"]=="_triage" for r in rows)} in `_triage/`: keyword hits from application domains, kept for the record). DeepSeek papers live in `../deepseek/`.', '']
    for sub in CATS:
        rs = [r for r in rows if r['category'] == sub]
        out += [f'## {sub} ({len(rs)})', '', '| Date | Paper | arXiv | Summary |', '|---|---|---|---|']
        out += [f"| {r['date']} | [{r['title']}]({r['file']}) | [{r['arxiv_id']}](https://arxiv.org/abs/{r['arxiv_id']}) | {r['summary'].replace('|','/')} |" for r in rs] + ['']
    open(f'{tmp}/INDEX.md', 'w').write('\n'.join(out))
    print('built', tmp)
