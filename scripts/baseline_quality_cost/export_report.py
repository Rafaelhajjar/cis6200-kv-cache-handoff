"""CSV evidence tables and standalone vector figures from accepted outputs."""
from pathlib import Path
from collections import defaultdict
import argparse,csv,json,math,statistics,sys,xml.etree.ElementTree as ET
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baseline_quality_cost import common as c
from baseline_quality_cost.locations import internal_load,internal_ref
import lazy_accuracy_selection as score

def checked(ref):
    c.require(c.sha(c.path(ref['path']))==ref['sha256'],'Reporting reference changed');return c.load(ref['path'])

def development_quality(path):
    from baseline_quality_cost.analyse import validate,summarize
    value=score.read_sealed(c.path(path))
    for reference in [value['join']]+value['gradebooks']:checked(reference)
    join,registration,cases,expected,manifests,books=validate(value['join']['path'],[r['path'] for r in value['gradebooks']])
    summaries,questions,_=summarize(join,cases,manifests,books)
    c.require(value['summaries']==summaries and value['questions']==questions,'Export quality differs from original sealed judgments')
    return value,{r['checkpoint_key']:r['manifest'] for r in join['generations']}

def auxiliary_cost_tables(costs,folder):
    from baseline_quality_cost.cost_summary import accepted
    workspace=[];coexistence=[];cold=[];refs={};seen=set();panels=[]
    for number,report in enumerate(costs,1):
        first_cfg,_=accepted(report['parts'][0]);manifest=checked(first_cfg['participant_manifest']);stage=manifest['stage'];panels.append(stage)
        for job in report['parts']:
            cfg,summary=accepted(job)
            c.require(cfg['participant_manifest']==first_cfg['participant_manifest'],'Export parts have different frozen participant manifests')
            warm_path=c.C/'jobs'/job/'v1/warmups.json';warm_ref=c.ref(warm_path);warm=checked(warm_ref)
            terminal=c.C/'jobs'/job/'v1/summary.json'
            c.require(c.path(warm_path).stat().st_mtime_ns<=c.path(terminal).stat().st_mtime_ns,
                      'Auxiliary warmups were modified after terminal summary creation')
            refs[job]={'observations':warm_ref,'terminal_summary':c.ref(terminal),
                'pinning_scope':'Auxiliary observation hash captured at export; original worker summary does not index this file; mtime precedes terminal summary'}
            if job in seen:continue
            seen.add(job)
            cold.append({'panel':stage,'job':job,'measurement_kind':'fresh_pair_setup_including_integrity_and_native_gate',
                'method_id':'A+B','seconds':warm['cold_pair_startup_seconds'],'scope':warm['scope'],
                'filesystem_cache_warmth':'Uncontrolled; not an OS-cold storage read','isolated_weight_load':False})
            for item in warm['kernel_warmups']:
                cold.append({'panel':stage,'job':job,'method_id':item['id'],'measurement_kind':'serving_instance_setup_including_mapper_integrity',
                    'seconds':item['fresh_adapter_instance_load_including_integrity_seconds'],
                    'scope':'Fresh Work instance; native controls have no adapter weight load; mapper checks included',
                    'filesystem_cache_warmth':item['filesystem_cache_warmth'],'isolated_weight_load':False})
                cold.append({'panel':stage,'job':job,'method_id':item['id'],'measurement_kind':'discarded_full_kernel_warmup_workload',
                    'seconds':item['kernel_warmup_seconds'],'scope':warm['warmup_scope'],
                    'filesystem_cache_warmth':item['filesystem_cache_warmth'],'isolated_weight_load':False})
        job=report['standalone_B_job'];cfg,summary=accepted(job)
        if job not in seen:
            seen.add(job);cold.append({'panel':stage,'job':job,'method_id':cfg['participant']['id'],'measurement_kind':'fresh_B_instance_weight_load',
                'seconds':summary['fresh_B_instance_weight_load_seconds'],'scope':summary['loading_scope'],
                'filesystem_cache_warmth':'Uncontrolled; not an OS-cold storage read','isolated_weight_load':True})
        for reference in report['raw_blocks']:
            block=checked(reference)
            if not block['valid_environment']:continue
            for item in block['measurements']:
                base={'panel':stage,'block':block['block'],'mode':block['mode'],'repetition':block['rep'],'document_id':block['document_id'],
                    'method_id':item['method_id'],'boundary':item['boundary'],'questions':item['questions']}
                if item['reader_workspace'] is not None:
                    workspace.append({**base,**item['reader_workspace'],
                        'scope':'Persistent workspace snapshot and shared-reader logical highwaters since process start, including warmups; neither per-request nor allocator peak'})
                if item['preparation_stage_profile'] is not None:
                    coexistence.append({**base,**item['preparation_stage_profile'],
                        'logical_required_source_bytes':item['logical_required_source_bytes'],
                        'retained_state_after_last_question_bytes':item['logical_retained_state_after_last_question_bytes'],
                        'scope':'Known unique live tensor storage at installation; not a transient peak'})
    if workspace:csv_table(folder/'reader-workspace.csv',workspace)
    if coexistence:csv_table(folder/'preparation-coexistence.csv',coexistence)
    csv_table(folder/'cold-loading.csv',cold)
    return refs,panels

def label(key):
    names={'kv_lingo':'Headwise KL','dense_qa':'Dense QA','cachelink':'Nonlinear QA','lazy_kd':'Lazy KD (fixed)',
        'lazy_gold':'Lazy gold (fixed)','native_A':'Native A','native_B':'Native B','cfm2':'CFM 2 layers','cfm8':'CFM 8 layers',
        'cachebridge2':'CacheBridge 2 layers','cachebridge8':'CacheBridge 8 layers'}
    for prefix in sorted(names,key=len,reverse=True):
        if key.startswith(prefix):
            suffix=''
            for n,seed in enumerate((62002911,62003012,62003013),1):
                if str(seed) in key:suffix=f' / seed {n}'
            if prefix in ('kv_lingo','dense_qa','cachelink'):suffix+=' @'+key.rsplit('@',1)[1]
            return names[prefix]+suffix
    return key

def color(key):
    for prefix,value in [('lazy_kd','#1f2937'),('lazy_gold','#6b7280'),('kv_lingo','#d95f02'),('dense_qa','#1b9e77'),
        ('cachelink','#7570b3'),('cachebridge','#e6ab02'),('cfm','#a6761d'),('native_B','#1f78b4'),('native_A','#33a2c2')]:
        if key.startswith(prefix):return value
    return '#777777'

def csv_table(path,rows):
    c.require(rows,'Empty reporting table')
    names=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=names);writer.writeheader();writer.writerows(rows)

def shared_preparation(folder):
    from baseline_quality_cost.configure import accepted
    rows=[];refs={}
    for job in ('features','initialize','fit-shared','bridge'):
        body,summary,parent=accepted(job);cfg_ref=c.ref(c.C/'jobs'/job/'v1/config.json')
        c.require(body['code_config_unchanged'] and body['input_pins_unchanged'],'Shared preparation proof incomplete')
        refs[job]={'summary':summary,'parent':parent,'config':cfg_ref}
        rows.append({'job':job,'elapsed_seconds_including_job_integrity_work':body['elapsed_seconds'],
            'source_pool_documents':256,'captured_documents':body.get('documents'),
            'paired_body_positions':body.get('positions'),'unique_calibration_articles_per_width':body.get('articles'),
            'unique_calibration_queries_per_width':body.get('queries'),'variants':' | '.join(body.get('methods',{})),
            'selected_SGD_updates':body['training_updates'],
            'scope':'Shared captured features, closed-form fitting or both-width calibration; no equal-SGD interpretation; see exact job config'})
    csv_table(folder/'shared-feature-fitting-calibration-work.csv',rows);return refs

def bars(rows,title,subtitle,unit,path,limit=None):
    width=1100;top=92;spacing=28;left=315;plot=620;bottom=top+len(rows)*spacing;height=bottom+88
    values=[r['value'] for r in rows if r['value'] is not None]
    c.require(values and all(math.isfinite(v) and v>=0 for v in values),'Invalid plotted metric')
    maximum=limit if limit else max([r.get('high',r['value']) for r in rows if r['value'] is not None])*1.12
    maximum=max(maximum,1e-9)
    svg=ET.Element('svg',{'xmlns':'http://www.w3.org/2000/svg','width':str(width),'height':str(height),'viewBox':f'0 0 {width} {height}'})
    ET.SubElement(svg,'rect',{'width':'100%','height':'100%','fill':'white'})
    def text(x,y,value,size=14,fill='#202124',anchor='start'):
        el=ET.SubElement(svg,'text',{'x':str(x),'y':str(y),'font-family':'Arial, Helvetica, sans-serif','font-size':str(size),
            'fill':fill,'text-anchor':anchor});el.text=value
    text(20,30,title,22);text(20,56,subtitle,12)
    for i in range(6):
        tick=maximum*i/5;x=left+plot*i/5
        ET.SubElement(svg,'line',{'x1':str(x),'y1':str(top-20),'x2':str(x),'y2':str(bottom),'stroke':'#e5e7eb'})
        text(x,bottom+24,f'{tick:.1f}',12,anchor='middle')
    for i,row in enumerate(rows):
        y=top+i*spacing;text(20,y+5,row['label'],13)
        value=row['value']
        if value is None:text(left+10,y+5,row.get('na_reason','Unavailable metric'),12,fill='#6b7280');continue
        c.require(value<=maximum,'Plotted bar exceeds declared axis')
        ET.SubElement(svg,'rect',{'x':str(left),'y':str(y-9),'width':str(plot*value/maximum),'height':'18','fill':row['color']})
        if 'low' in row:
            lo,hi=[left+plot*row[k]/maximum for k in ('low','high')]
            ET.SubElement(svg,'line',{'x1':str(lo),'x2':str(hi),'y1':str(y),'y2':str(y),'stroke':'#111','stroke-width':'1.5'})
            for x in (lo,hi):ET.SubElement(svg,'line',{'x1':str(x),'x2':str(x),'y1':str(y-5),'y2':str(y+5),'stroke':'#111'})
        text(1060,y+5,f'{value:.2f}',13,anchor='end')
    text(left+plot/2,bottom+52,unit,14,anchor='middle')
    ET.SubElement(svg,'metadata').text=json.dumps({'rows':rows,'axis_minimum':0,'axis_maximum':maximum,'source':'accepted local study artifacts'},allow_nan=False)
    path.write_text(ET.tostring(svg,encoding='unicode')+'\n')

def quality_plot(quality,keys,out,title):
    import numpy as np
    rows=[];index={s['checkpoint_key']:s for s in quality['summaries']}
    for key in keys:
        s=index[key];values=np.array([d['numerator']/d['denominator'] for d in s['per_document']])
        rng=np.random.default_rng(62003001);draws=rng.integers(0,len(values),size=(20000,len(values)))
        lo,hi=np.quantile(values[draws].mean(1),[.025,.975])
        rows.append({'label':label(key),'value':100*s['metric_fraction'],'low':100*float(lo),'high':100*float(hi),'color':color(key),'checkpoint_key':key})
    bars(rows,title,'Two model reviewers; human validation pending. Lines: document-bootstrap 95% intervals; training-seed/judge uncertainty remains.', 'Joint complete and source-supported QA (%)',out,100)

def tradeoff_plot(points,title,subtitle,note,path):
    """Development point estimates only; numbered markers retain exact coordinates."""
    c.require(points and all(math.isfinite(p['latency_ms']) and p['latency_ms']>=0 and
        math.isfinite(p['development_QA_percent']) and 0<=p['development_QA_percent']<=100 for p in points),
        'Invalid quality/latency point')
    width,height=1400,670;left,top,pw,ph=90,125,700,430
    xmax=max(1,max(p['latency_ms'] for p in points)*1.12)
    svg=ET.Element('svg',{'xmlns':'http://www.w3.org/2000/svg','width':str(width),'height':str(height),'viewBox':f'0 0 {width} {height}'})
    ET.SubElement(svg,'rect',{'width':'100%','height':'100%','fill':'white'})
    def text(x,y,value,size=13,anchor='start',**extra):
        attrs={'x':str(x),'y':str(y),'font-family':'Arial, Helvetica, sans-serif','font-size':str(size),
            'fill':'#202124','text-anchor':anchor,**extra}
        node=ET.SubElement(svg,'text',attrs);node.text=value
    text(20,30,title,22);text(20,58,subtitle,13);text(20,82,note,12)
    for n in range(6):
        x=left+pw*n/5;y=top+ph-ph*n/5
        ET.SubElement(svg,'line',{'x1':str(x),'x2':str(x),'y1':str(top),'y2':str(top+ph),'stroke':'#e5e7eb'})
        ET.SubElement(svg,'line',{'x1':str(left),'x2':str(left+pw),'y1':str(y),'y2':str(y),'stroke':'#e5e7eb'})
        text(x,top+ph+25,f'{xmax*n/5:.1f}',12,'middle');text(left-12,y+4,str(n*20),12,'end')
    text(left+pw/2,top+ph+55,'Latency (milliseconds)',14,'middle')
    text(24,top+ph/2,'Complete and source-supported QA (%)',14,'middle',transform=f'rotate(-90 24 {top+ph/2})')
    positions=[(left+pw*p['latency_ms']/xmax,top+ph-ph*p['development_QA_percent']/100) for p in points]
    boxes=[]
    for i,(point,(x,y)) in enumerate(zip(points,positions),1):
        tint=color(point['checkpoint_key'])
        ET.SubElement(svg,'circle',{'cx':str(x),'cy':str(y),'r':'5','fill':tint,'stroke':'white','stroke-width':'1'})
        candidates=[];tw=9+8*len(str(i))
        for dy in (-9,14,-27,32,-45,50,-63,68):
            for dx in (10,-tw-8,28,-tw-26):
                tx=min(left+pw-tw,max(left+4,x+dx));ty=min(top+ph-3,max(top+15,y+dy))
                box=(tx-2,ty-13,tx+tw,ty+3)
                overlaps=sum(not(box[2]<b[0] or box[0]>b[2] or box[3]<b[1] or box[1]>b[3]) for b in boxes)
                overlaps+=sum(box[0]-5<=px<=box[2]+5 and box[1]-5<=py<=box[3]+5 for j,(px,py) in enumerate(positions) if j!=i-1)
                candidates.append((10000*overlaps+abs(tx-x)+abs(ty-y),tx,ty,box))
        _,tx,ty,box=min(candidates);boxes.append(box)
        ET.SubElement(svg,'line',{'x1':str(x),'y1':str(y),'x2':str(tx),'y2':str(ty-4),'stroke':'#9ca3af','stroke-width':'.7'})
        text(tx,ty,str(i),12,**{'paint-order':'stroke','stroke':'white','stroke-width':'3','stroke-linejoin':'round'})
        ly=top+10+(i-1)*21
        ET.SubElement(svg,'circle',{'cx':'835','cy':str(ly-4),'r':'4','fill':tint})
        text(848,ly,f'{i}. '+label(point['checkpoint_key'])+' / '+point['panel'],12)
    text(20,645,'Point estimates only. No best-seed selection. Paired uncertainty and all raw-state exclusions are reported separately.',12)
    ET.ElementTree(svg).write(path,encoding='unicode',xml_declaration=True)

def quality_cost_tradeoffs(cost_rows,folder):
    """Each stage/seed stays separate; unavailable ordinary-A points are never zero."""
    specs=[('quality-vs-switch-time','controlled','required-source',1,'switch_to_first_token_seconds',True,
        'Development QA versus warm switching latency',
        'Timing: 8 docs x 4 reps, one question; QA: 135 questions / 32 docs. A+B resident; ordinary A cache available.'),
        ('quality-vs-natural-answer-time','natural','full-pipeline','all','answer_seconds_per_question',False,
        'Development QA versus natural complete-answer time',
        'A+B resident; 135 questions / 32 docs, two timing reps; document preparation paid once; each method has its own answer lengths.')]
    table=[]
    for name,mode,boundary,n,metric,ordinary,title,subtitle in specs:
        selected=sorted((r for r in cost_rows if r['mode']==mode and r['boundary']==boundary and r['questions_per_document']==n),
            key=lambda r:(r['panel'],r['checkpoint_key']))
        c.require(selected,'Missing quality/latency population')
        points=[];omitted=0
        for row in selected:
            unavailable=ordinary and not row['ordinary_A_cache_applicable'];value=row[metric]
            c.require(value is not None and math.isfinite(value) and value>=0,'Missing/nonfinite answer or switch latency')
            entry={'figure':name,'panel':row['panel'],'checkpoint_key':row['checkpoint_key'],
                'latency_ms':None if unavailable else value*1000,'development_QA_percent':row['grounded_QA_fraction']*100,
                'applicable':not unavailable,'exclusion_reason':'N/A: required raw A state absent from an ordinary A cache' if unavailable else '',
                'mode':mode,'boundary':boundary,'questions_per_document':n,'latency_metric':metric}
            table.append(entry)
            if unavailable:omitted+=1
            else:points.append(entry)
        note=(f'Native B reads the document. {omitted} raw-state points are N/A; listed in the CSV, never plotted at zero. ' if ordinary else
              'Native B prefills B directly; transfers use A then B. ')+ 'Model-judged QA; human validation pending.'
        tradeoff_plot(points,title,subtitle,note,folder/(name+'.svg'))
    csv_table(folder/'quality-cost-tradeoffs.csv',table)

def seed_and_paired_tables(quality,keys,folder,prefix,dev_manifest_refs):
    import numpy as np
    index={s['checkpoint_key']:s for s in quality['summaries']};baseline='lazy_kd@720'
    c.require(baseline in index,'Fixed primary lazy reference missing')
    vector=lambda key:{r['document_id']:r['numerator']/r['denominator'] for r in index[key]['per_document']}
    base=vector(baseline);docs=sorted(base);rng=np.random.default_rng(62003001)
    draws=rng.integers(0,len(docs),size=(20000,len(docs)));means={};seed_rows=[]
    for family in ('kv_lingo','dense_qa','cachelink'):
        points=sorted(k for k in keys if k.startswith(family+'-'))
        if not points:continue
        values=[index[k]['metric_fraction'] for k in points]
        c.require(len(points) in (1,3),'Training-seed summary must contain the first seed or all three frozen seeds')
        selection=c.load(c.C/'selections'/f'{family}.json');deterministic=selection['cumulative_step']==0
        from baseline_quality_cost.participants import selected_generation
        seeds=[]
        for key in points:
            manifest=checked(dev_manifest_refs[key]);descriptor=checked(manifest['checkpoint']);seed=descriptor['extra']['seed'];seeds.append(seed)
            c.require(manifest['method']==family and dev_manifest_refs[key]==selected_generation(selection,seed),
                'Seed export differs from frozen selected recipe/horizon/checkpoint')
        if len(points)==3:c.require(set(seeds)=={62002911,62003012,62003013},'Training-seed summary duplicated/omitted a frozen seed')
        c.require(not deterministic or len(points)==1,'Zero-update references must not become fake trained replicas')
        vectors=[vector(k) for k in points];c.require(all(set(v)==set(base) for v in vectors),'Paired document population differs')
        means[family+'_selected_seed_mean']={d:sum(v[d] for v in vectors)/len(vectors) for d in docs}
        seed_rows.append({'family':family,'actual_scored_checkpoints':len(points),'trained_seeds':0 if deterministic else len(points),
            'mean_QA_fraction':sum(values)/len(values),'sample_seed_standard_deviation':statistics.stdev(values) if len(values)>1 else None,
            'minimum_QA_fraction':min(values),'maximum_QA_fraction':max(values),
            'checkpoint_keys':' | '.join(points),'status':'identical deterministic function references; no empirical training-seed spread' if deterministic else
                'all_three_frozen_seeds' if len(points)==3 else 'first_seed_only_replication_pending'})
    contrasts=[]
    for key in sorted(keys):means[key]=vector(key)
    for key,v in sorted(means.items()):
        if key==baseline:continue
        c.require(set(v)==set(base),'Contrast document population differs')
        delta=np.array([v[d]-base[d] for d in docs]);lo,hi=np.quantile(delta[draws].mean(1),[.025,.975])
        contrasts.append({'method_or_seed_mean':key,'reference':baseline,'difference_percentage_points':float(delta.mean()*100),
            'document_bootstrap_95_low_percentage_points':float(lo*100),'document_bootstrap_95_high_percentage_points':float(hi*100),
            'documents':len(docs),'draws':20000,'seed':62003001,
            'scope':'Document sampling conditional on saved systems; excludes training-seed and judge uncertainty'})
    if seed_rows:csv_table(folder/(prefix+'-training-seed-summary.csv'),seed_rows)
    if contrasts:csv_table(folder/(prefix+'-paired-differences.csv'),contrasts)

def export(quality_path,cost_paths,out,final_path=None):
    c.require(not c.path(out).exists(),'Evidence export directory is immutable');folder=c.path(out);folder.mkdir(parents=True)
    quality,dev_refs=development_quality(quality_path);costs=[c.load(path) for path in cost_paths]
    c.require(all(v['status']=='accepted_full_development_cost_matrix' for v in costs),'Cost export requires complete accepted matrices')
    auxiliary_refs,panel_names=auxiliary_cost_tables(costs,folder)
    preparation_refs=shared_preparation(folder)
    provided_summaries={s['checkpoint_key']:s for s in quality['summaries']}
    keys=set();cost_rows=[];standalone=[]
    for panel,report in enumerate(costs,1):
        checked(report['quality']);scored,scored_refs=development_quality(report['quality']['path'])
        scored_summaries={s['checkpoint_key']:s for s in scored['summaries']}
        for row in report['summaries']:
            key=row['checkpoint_key'];keys.add(key)
            c.require(scored_refs[key]==dev_refs[key] and scored_summaries[key]==provided_summaries[key] and
                row['grounded_QA_fraction']==provided_summaries[key]['metric_fraction'],'Timed-point quality/manifest differs from provided cumulative quality')
            cost_rows.append({'panel':panel_names[panel-1],'report_index':panel,**{k:row[k] for k in ('mode','boundary','questions_per_document','method_id','checkpoint_key','ordinary_A_cache_applicable','grounded_QA_fraction')},
                **{metric:value['mean'] for metric,value in row['metrics'].items()},
                **{metric+'_eligible_documents':value['documents'] for metric,value in row['metrics'].items()}})
        for row in report['standalone_B']['serving_summaries']:
            standalone.append({'panel':panel_names[panel-1],**{k:row[k] for k in ('boundary','questions_per_document')},
                'resident_model_roles':'B only',**{k:v['mean'] for k,v in row['metrics'].items()},
                **{k+'_eligible_documents':v['documents'] for k,v in row['metrics'].items()}})
    qrows=[{k:v for k,v in row.items() if k not in ('per_document','exact_metric')}|{'timed_system':row['checkpoint_key'] in keys} for row in quality['summaries']]
    csv_table(folder/'development-quality-all-checkpoints.csv',qrows);csv_table(folder/'serving-costs.csv',cost_rows);csv_table(folder/'standalone-B.csv',standalone)
    qindex={s['checkpoint_key']:s for s in quality['summaries']};c.require(keys<=set(qindex),'Timed checkpoint has no same-point quality')
    seed_and_paired_tables(quality,keys,folder,'development',dev_refs)
    quality_plot(quality,sorted(keys),folder/'development-quality.svg','Development QA of timed systems — exploratory')
    quality_cost_tradeoffs(cost_rows,folder)
    for metric,boundary,name,title,unit,ordinary in [
        ('switch_to_first_token_seconds','required-source','ordinary-A-switch.svg','Development: switch from an existing ordinary A cache','Milliseconds to first answer token',True),
        ('decode_seconds_per_transition','prepared-state','sequential-decode.svg','Development: sequential generation on identical histories','Milliseconds per subsequent-token transition',False),
        ('logical_state_and_adapter_bytes','prepared-state','retained-state.svg','Development: active retained cache and adapter storage','MiB of cache + adapter storage',False),
        ('decode_seconds_per_transition','full-pipeline','natural-sequential-decode.svg','Development: normal-feedback natural decoding','Milliseconds per subsequent-token transition',False),
        ('answer_seconds_per_question','full-pipeline','natural-answer-time.svg','Development: natural complete-answer time','Milliseconds per answer; each method\u2019s document preparation paid once',False)]:
        rows=[]
        for row in cost_rows:
            natural=name.startswith('natural-')
            if row['mode']!=('natural' if natural else 'controlled') or row['boundary']!=boundary or row['questions_per_document']!=('all' if natural else 1):continue
            value=row[metric]
            if ordinary and not row['ordinary_A_cache_applicable']:value=None
            scale=1/(1024**2) if metric.endswith('bytes') else 1000
            rows.append({'label':label(row['checkpoint_key'])+f' / panel {row["panel"]}',
                'value':None if value is None else value*scale,'color':color(row['checkpoint_key']),'checkpoint_key':row['checkpoint_key'],
                'na_reason':'N/A: raw A state required' if ordinary and not row['ordinary_A_cache_applicable'] else 'No positive decode transitions'})
        subtitle='135 questions / 32 docs, 2 reps; native B prefills B directly; transfers use A\u2192B. Output lengths/eligible counts: CSV.' if natural else '8 documents, 4 reps, one question; supplied histories and deferred GPU argmax copies; frozen panel labels.'
        bars(rows,title,subtitle,unit,folder/name)
    training=[];training_memory=[]
    for summary_path in c.path(c.C/'jobs').glob('train-*/*/summary.json'):
        summary=internal_load(summary_path);cfg=internal_load(summary_path.parent/'config.json')
        parent=c.load(c.C/'control/jobs'/f'{cfg["job"]}--{cfg["attempt"]}.json')
        if parent['status']!='complete' or parent['exit_code']!=0:continue
        c.require(parent['summary_sha256']==c.sha(summary_path),'Training summary changed')
        events=[json.loads(line) for line in (summary_path.parent/'events.jsonl').read_text().splitlines()]
        steps=[r for r in events if r['stage']=='optimizer_step']
        c.require(len(steps)==summary['selected_training_updates'],'Training work/step coverage differs')
        norms=[r['gradient_norm'] for r in steps]
        maintenance=cfg.get('training_memory_maintenance') if cfg['family']=='cachelink' else None
        for row in steps:
            if 'cache_maintenance_seconds' in row:
                training_memory.append({'checkpoint_name':cfg['checkpoint_name'],'family':cfg['family'],'seed':cfg['seed'],
                    'phase':cfg['phase'],'step':row['phase_step'],'cumulative_step':row['cumulative_step'],'utc':row['utc'],
                    'total_step_seconds':row['seconds'],**{k:v for k,v in row.items() if k.startswith('mps_') or k in
                        ('cache_maintenance_seconds','python_unreachable_objects_collected','memory_scope')}})
        training.append({k:cfg[k] for k in ('checkpoint_name','family','seed','phase','learning_rate','phase_steps')}|
            {k:summary[k] for k in ('selected_training_updates','scored_positions','training_seconds','elapsed_seconds',
                'optimizer_schedule_horizon','executed_phase_horizon')}|
            summary['work_accounting']|{'gradient_clip_threshold':1,'updates_above_clip_threshold':sum(v>1 for v in norms),
                'memory_maintenance_applied':bool(maintenance),'memory_maintenance_reference':None if maintenance is None else maintenance['path'],
                'unique_questions':len({r['example_id'] for r in steps}),'unique_documents':len({r['document_id'] for r in steps}),
                'maximum_gradient_norm':max(norms),'mean_training_loss':sum(r['loss'] for r in steps)/len(steps),
                'mean_training_ce_diagnostic':sum(r['ce'] for r in steps)/len(steps),
                'mean_training_kl_diagnostic':sum(r['kl'] for r in steps)/len(steps)})
    if training:csv_table(folder/'new-challenger-training-work.csv',training)
    if training_memory:csv_table(folder/'training-memory-maintenance.csv',training_memory)
    quantile_refs=[];quantile_rows=[]
    from baseline_quality_cost.cost_descriptives import summarize as descriptive
    for number,path in enumerate(cost_paths,1):
        ref=descriptive(c.ref(path),out+f'/request-quantiles-{number}.json');quantile_refs.append(ref);q=checked(ref)
        c.require(q['source_cost_report']==c.ref(path),'Quantile export uses another cost report')
        for row in q['summaries']:
            for metric,stats in row['metrics'].items():
                quantile_rows.append({k:v for k,v in row.items() if k!='metrics'}|{'panel':panel_names[number-1],'metric':metric,
                    'unit':'seconds_per_transition' if metric.endswith('per_transition') else 'seconds',**stats})
    csv_table(folder/'request-latency-quantiles.csv',quantile_rows)
    final_ref=None
    if final_path:
        final=score.read_sealed(c.path(final_path));c.require(final['status']=='one_shot_model_judged_final_test_complete','Final evaluation incomplete')
        csv_table(folder/'final-test-quality.csv',[{k:v for k,v in row.items() if k not in ('per_document','exact_metric')} for row in final['summaries']])
        quality_plot(final,[r['checkpoint_key'] for r in final['summaries']],folder/'final-test-quality.svg','One-shot held-out QA — model-judged')
        checked(final['join']);final_join=score.read_sealed(c.path(final['join']['path']))
        final_dev_refs={r['participant']['id']:r['participant']['generation'] for r in final_join['generations']}
        seed_and_paired_tables(final,{r['checkpoint_key'] for r in final['summaries']},folder,'final-test',final_dev_refs)
        final_ref=c.ref(final_path)
    acceptance={'status':'tables_and_vector_figures_exported','development_quality':c.ref(quality_path),'cost_reports':[c.ref(p) for p in cost_paths],
        'final_quality':final_ref,'outputs':{p.name:internal_ref(p) for p in folder.iterdir() if p.is_file()},
        'auxiliary_warmups':auxiliary_refs,'request_quantile_reports':quantile_refs,
        'shared_preparation':preparation_refs,
        'historical_incumbent_training':c.ref(c.P/'TRAINING-LINEAGE.json'),
        'training_table_scope':'New challenger gradient work only; shared feature/fitting/calibration preparation and historical incumbent exposure are separate evidence',
        'quality_intervals':'Document sampling conditional on the fitted systems; not training-seed or judge uncertainty',
        'memory_scope':'Retained-state figure counts logical cache+adapter storage; actual process/receiver snapshots and B-only controls are in CSV',
        'cold_scope':'Fresh-instance loading and uncontrolled filesystem warmth; no artificial weight offload was added to resident-model timings',
        'human_reviewed':False,'visual_review_status':'pending'}
    c.write(folder/'EXPORT-ACCEPTANCE.json',acceptance);return acceptance

def main():
    p=argparse.ArgumentParser();p.add_argument('--quality',required=True);p.add_argument('--cost',action='append',required=True);p.add_argument('--out',required=True);p.add_argument('--final-quality')
    a=p.parse_args();print(json.dumps(export(a.quality,a.cost,a.out,a.final_quality)))
if __name__=='__main__':main()

