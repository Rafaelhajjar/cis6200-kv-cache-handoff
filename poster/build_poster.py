"""Reframe the poster around the current comparison, without changing research state."""
import csv
import json
from pypdf import PdfReader
import layout as v3

b=v3.b
S=b.Scene
OUT=b.OUT
BLUE,INK,GRAY,TEAL,PURPLE,ORANGE,RULE=v3.BLUE,v3.INK,v3.GRAY,v3.TEAL,v3.PURPLE,v3.ORANGE,v3.RULE
R=b.REPO/'reports/2026-11-30-baseline-quality-cost-run'
QA_PATH=R/'firstseed-screen-tables/all-firstseed-QA.csv'
DIFF_PATH=R/'firstseed-screen-tables/paired-deviation-from-fixed-lazy.csv'
STOP_PATH=R/'STOP-RECEIPT.json'
with QA_PATH.open() as f:QA={row['checkpoint_key']:row for row in csv.DictReader(f)}
with DIFF_PATH.open() as f:DIFF={row['method']:row for row in csv.DictReader(f)}
STOP=json.loads(STOP_PATH.read_text())
assert STOP['cost']['accepted_full_reports']==0
assert STOP['completed']['firstseed_qa_points']==26
assert len(QA)==26
assert all(int(row['documents'])==32 and int(row['question_denominator'])==135 for row in QA.values())

CHOSEN=[
 ('cachelink-s62002911-a@960','CacheLink-style nonlinear',BLUE),
 ('kv_lingo-s62002911-a@600','KV-Lingo-style headwise',INK),
 ('dense_qa-s62002911-a@600','Dense QA',INK),
 ('lazy_kd@720','Routed lazy + distillation',TEAL),
 ('lazy_gold@720','Routed lazy + gold CE',TEAL),
 ('native_B@0','Native B',PURPLE),
 ('native_A@0','Native A',INK),
]

def pct(k):return 100*float(QA[k]['metric_fraction'])

def contrast_plot():
    s=S(794,272)
    s.text(0,0,'QA difference from fixed lazy (percentage points)',23,INK,'bold')
    x,y,w,h=236,52,472,157
    def xx(z):return x+(z+10)/25*w
    for val in [-10,-5,0,5,10,15]:
        s.line(xx(val),y-9,xx(val),y+h,RULE,1 if val else 2,'4 5' if val==0 else None)
        s.text(xx(val),y+h+10,f'{val:+d}' if val else '0',18,GRAY,align='center')
    rows=[('cachelink-s62002911-a@960','Nonlinear',BLUE),('kv_lingo-s62002911-a@600','Headwise',INK),('dense_qa-s62002911-a@600','Dense',INK),('native_B@0','Native B',PURPLE)]
    for i,(key,title,col) in enumerate(rows):
        yy=y+10+i*43
        r=DIFF[key];lo=float(r['document_bootstrap_95_low_percentage_points']);hi=float(r['document_bootstrap_95_high_percentage_points']);mid=float(r['difference_percentage_points'])
        assert -10<=lo<=mid<=hi<=15
        s.text(0,yy-11,title,23,col,'bold')
        s.line(xx(lo),yy,xx(hi),yy,col,3)
        s.line(xx(lo),yy-5,xx(lo),yy+5,col,2)
        s.line(xx(hi),yy-5,xx(hi),yy+5,col,2)
        s.circle(xx(mid),yy,5.3,col)
        s.text(794,yy-11,f'{mid:+.2f}',22,col,'bold','right')
    s.text(x,y+h+45,'← Lazy higher',19,TEAL,'bold')
    s.text(x+w,y+h+45,'Baseline higher →',19,BLUE,'bold','right')
    return s

def conclusion(s):
    v3.bar(s,42,1316,1646,'MAIN FINDING AND SCIENTIFIC LIMITS',25)
    v3.para(s,57,1375,1610,'Routed lazy attention supports QA from A’s cache without materializing B’s document prefix. In our first-seed screen, a larger nonlinear mapper scored higher on model-judged QA. Lazy’s intended quality–cost advantage remains unestablished.',25,31)
    blocks=[
        (57,'IMPLEMENTED','Source-conditioned routing and lazy execution of its own routed affine map. Both language models remain frozen.'),
        (605,'OBSERVED','Nonlinear: 100/135 accepted answers. Lazy: 90/135. Different capacities, support and objectives prevent a routing-only conclusion.'),
        (1150,'UNRESOLVED','No accepted cost matrix. One seed; model judgments. Human review, replicas and the sealed final test remain pending.')]
    for x,title,body in blocks:
        s.text(x,1471,title,23,BLUE,'bold')
        v3.para(s,x,1508,510,body,22,26)
    s.line(581,1471,581,1592,RULE,1)
    s.line(1126,1471,1126,1592,RULE,1)

def build():
    s=S(2592,1728);s.rect(0,0,2592,1728,'#FFFFFF')
    s.rect(24,18,2544,148,BLUE)
    s.text(1296,38,'Evaluating Routed Lazy KV-Cache Handoff',55,'#FFFFFF','bold','center')
    s.text(1296,106,'Can direct source-cache reads compete with materialized translation?',28,'#FFFFFF','bold','center')
    s.text(1296,142,'Rafael Hajjar  |  University of Pennsylvania  |  CIS 6200',22,'#FFFFFF',align='center')
    s.text(54,55,'UNIVERSITY OF',22,'#FFFFFF','bold');s.text(54,87,'PENNSYLVANIA',27,'#FFFFFF','bold')
    s.text(2535,53,'CIS 6200',31,'#FFFFFF','bold','right');s.text(2535,94,'FALL 2026',23,'#FFFFFF',align='right')
    s.rect(24,187,1688,1427,stroke=BLUE,sw=1.8);s.rect(1730,187,838,1427,stroke=BLUE,sw=1.8)
    v3.bar(s,24,187,1688,'METHOD: ROUTE SOURCE HEADS AND READ THE CACHE LAZILY',27)
    v3.bar(s,1730,187,838,'COMPARISON AND CURRENT EVIDENCE',26)
    v3.head(s,42,249,1646,'RESEARCH QUESTION')
    qend=v3.para(s,42,291,1646,'A has already read a document. Can frozen B answer from A’s key/value cache through a sparse, learned reader? We test whether direct cache reads offer a useful quality–cost trade-off against strong translation baselines.',24,29)
    assert qend<=353
    s.line(862,365,862,1296,RULE,1,'4 5')
    v3.head(s,42,365,800,'MODEL HANDOFF')
    v3.para(s,42,407,800,'A: Qwen3-0.6B. B: Qwen3-1.7B. Both frozen: 28 layers, 8 KV heads, head width 128.',23,28)
    s.embed(v3.handoff(),42,488)
    v3.para(s,42,759,800,'Fig. 1. A reads the document before the question. B computes its own question/answer tail. The transferred document prefix comes entirely from A.',21,26,GRAY)
    v3.head(s,42,852,800,'BASELINE FAMILIES')
    entries=[
        ('fixed','Headwise (KV-Lingo-style)','Same-head affine maps; native-B KL training. Materialized receiver cache.'),
        ('dense','Dense QA','All-head affine maps trained on gold QA. Materialized receiver cache.'),
        ('dense','Nonlinear (CacheLink-style)','Eight-layer fitted base + nonlinear residual. Materialized receiver cache.'),
        ('lazy','Routed lazy (ours)','One of 4 source heads per position. Keep A’s cache + routes; fold maps into reads.')]
    for i,(kind,title,body) in enumerate(entries):
        yy=897+i*89
        s.embed(v3.connectivity(kind),48,yy)
        s.text(276,yy,title,24,TEAL if kind=='lazy' else INK,'bold')
        v3.para(s,276,yy+33,557,body,21,24)
    v3.para(s,42,1258,800,'Interface parameters: headwise 7.34M; dense 58.78M; lazy 29.82M. Nonlinear: 154.17M trainable + 469.82M fitted base.',19,23,GRAY)
    v3.head(s,884,365,804,'POSITION-WISE HEAD ROUTING')
    v3.para(s,884,407,804,'For target head h, candidates are (h + {0,1,2,3}) mod 8 at the same layer. A source-conditioned router selects one expert per position; K and V share the route.',23,28)
    s.embed(v3.routes(),884,505)
    v3.para(s,884,834,804,'Fig. 2. Colored entries are selected K/V pairs (schematic, not measured routes). Only one source head is read per target head and position.',20,25,GRAY)
    s.embed(v3.group_strip(),884,895)
    v3.head(s,884,1015,804,'FOLD MAPS INTO THE ATTENTION READ [1]')
    s.embed(v3.lazy_read(),884,1060,.98)
    conclusion(s)

    x,w=1750,794
    v3.head(s,x,249,w,'SHARED-QA DEVELOPMENT SCREEN')
    v3.para(s,x,291,w,'RepLiQA [2]: 256 train documents / 998 questions; 32 dev documents / 135 questions. Both language models frozen. The 26-point first-seed screen selects baseline checkpoints; lazy stays fixed. Two blind AI reviewers assess complete, source-supported answers.',22,27)
    s.text(x,425,'Table 1. Strict QA (%); equal-document weighting',23,INK,'bold')
    s.text(x,464,'System / local recipe',22,GRAY,'bold');s.text(x+w,464,'QA (%)',22,GRAY,'bold','right')
    s.line(x,494,x+w,494,BLUE,1.3)
    for i,(key,title,color) in enumerate(CHOSEN):
        yy=509+i*36
        if key=='lazy_kd@720':s.rect(x-5,yy-6,w+10,34,'#E5F0EF')
        style='bold' if key in ['lazy_kd@720','cachelink-s62002911-a@960'] else 'regular'
        s.text(x,yy,title,23,color,style);s.text(x+w,yy,f'{pct(key):.2f}',25,color,style,'right')
    for i,(title,value) in enumerate([
        ('CacheBridge (2 / 8-layer)',f"{pct('cachebridge2@0'):.2f} / {pct('cachebridge8@0'):.2f}"),
        ('CFM (2 / 8-layer)',f"{pct('cfm2@0'):.2f} / {pct('cfm8@0'):.2f}")]):
        yy=509+(7+i)*36;s.text(x,yy,title,23,GRAY);s.text(x+w,yy,value,24,GRAY,align='right')
    s.line(x,839,x+w,839,BLUE,1.3)
    nl=DIFF['cachelink-s62002911-a@960']
    s.text(x,858,f"Nonlinear − lazy: +{float(nl['difference_percentage_points']):.2f} pp [1.56, 13.39]",27,BLUE,'bold')
    fend=v3.para(s,x,904,w,'Local recipe adaptations, not full paper reproductions. Training histories differ. One seed, AI judgments and development selection; human review pending.',20,24,GRAY)
    assert fend<=960
    s.embed(contrast_plot(),x,968)
    v3.para(s,x,1245,w,'Fig. 3. Exploratory paired-document 95% intervals. They exclude judge and training-seed uncertainty and are not adjusted for selection.',20,24,GRAY)
    v3.head(s,x,1313,w,'CAPACITY AND COST LIMITS')
    v3.para(s,x,1358,w,'The nonlinear system is substantially larger: 154.17M trainable residual coefficients plus a 469.82M fitted base, versus lazy’s 29.82M. Quality gaps do not isolate routing or nonlinearity.',22,26)
    s.text(x,1468,'Cost comparison stopped before acceptance',25,ORANGE,'bold')
    v3.para(s,x,1507,w,'A document exceeded the preset swap-growth limit on both allowed attempts. Partial timings remain preserved; no full latency/memory comparison was accepted.',22,26)
    s.text(x,1591,'No speedup or retained-memory advantage is established.',20,GRAY)

    s.rect(24,1632,2544,77,BLUE)
    s.text(43,1646,'[1] Castin et al. KV-Lingo (2026), App. Z: query/value folding. arxiv.org/abs/2609.32610   [2] Monteiro et al. RepLiQA (2024). arxiv.org/abs/2406.11811',18,'#FFFFFF')
    s.text(43,1675,'[3] Qiu et al. CacheLink (2026). arxiv.org/abs/2610.15509   [4] Qu et al. CacheBridge (2026). arxiv.org/abs/2609.00891',18,'#FFFFFF')
    s.text(2543,1647,'WORKING DRAFT 04',20,'#FFFFFF','bold','right');s.text(2543,1677,'1 DECEMBER 2026',20,'#FFFFFF',align='right')
    return s

def main():
    s=build();s.pdf(OUT/'cis6200-poster-v4.pdf','Evaluating Routed Lazy KV-Cache Handoff — draft 04')
    s.svg(OUT/'cis6200-poster-v4-editable.svg','Evaluating Routed Lazy KV-Cache Handoff — editable draft 04')
    q=contrast_plot();q.pdf(OUT/'baseline-contrasts-v4.pdf','Selected baseline QA differences from fixed lazy');q.svg(OUT/'baseline-contrasts-v4.svg','Selected baseline QA differences from fixed lazy')
    bad=[r for r in s.text_bounds if r[0]<0 or r[1]<0 or r[0]+r[2]>s.w+.01 or r[1]+r[3]>s.h+.01]
    assert not bad,bad
    r=PdfReader(OUT/'cis6200-poster-v4.pdf');assert len(r.pages)==1
    assert (float(r.pages[0].mediabox.width),float(r.pages[0].mediabox.height))==(2592,1728)
    t=r.pages[0].extract_text()
    for token in ['74.22','69.43','69.27','66.93','65.21','WORKING DRAFT 04','No speedup']:
        assert token in t,token
    assert '+6.09' not in t and '50.95' not in t
    pins=[QA_PATH,DIFF_PATH,STOP_PATH,R/'REPORT.md',R/'PARAMETER-BUDGETS-V2.json',R/'FIRSTSEED-SELECTION-INDEPENDENT-REVIEW.json']
    ev={'artifact':'Poster draft 04','date':'2026-12-01','page_inches':[36,24],
        'message':'Working lazy architecture; stronger nonlinear development score; practical quality-cost benefit unestablished.',
        'population':{'training_docs':256,'training_questions':998,'dev_docs':32,'dev_questions':135,'model_judged':True,'human_validated':False,'training_seeds':1,'final_test':'sealed; not evaluated'},
        'sources':{str(p.relative_to(b.REPO)):b.sha(p) for p in pins},
        'quality_rows':{key:QA[key] for key,_,_ in CHOSEN},
        'cost':'stopped at preset resource gate; no accepted complete cost matrix; no cost frontier or speedup claim',
        'prior_results':'Nov28 F1 comparison removed from main panel; retained in earlier drafts and scientific source study, not pooled with this metric.',
        'architecture':'Unchanged implementation-faithful schematic; source routes fixed before question, native-tail joint normalization, no B document prefix in lazy.',
        'no_new_model_jobs':True,'research_checkout':'read only','changes':'poster outputs only'}
    (OUT/'poster-v4-evidence.json').write_text(json.dumps(ev,indent=2)+'\n')
    print('Poster draft 04 exported: current baseline comparison and qualified negative finding; 36 x 24 inches.')

if __name__=='__main__':main()
