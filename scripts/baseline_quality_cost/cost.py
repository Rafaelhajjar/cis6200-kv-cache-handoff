"""Paired cyclic-order cost blocks; pressure incidents retain invalid evidence."""
from pathlib import Path
import gc,json,os,random,re,shutil,subprocess,sys,time,threading
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baseline_quality_cost import common as c
from baseline_quality_cost.observed_job import Job
from baseline_quality_cost.locations import internal_ref

def environment():
    swap=subprocess.run(['sysctl','-n','vm.swapusage'],text=True,capture_output=True,check=True,timeout=5).stdout.strip()
    match=re.search(r'used\s*=\s*([0-9.]+)([MG])',swap);c.require(match,'Cannot read swap accounting')
    pressure=subprocess.run(['sysctl','-n','kern.memorystatus_vm_pressure_level'],text=True,capture_output=True,check=True,timeout=5).stdout.strip()
    c.require(pressure.isdigit(),'Cannot read memory pressure level')
    return {'utc':c.utc(),'swap_used_bytes':int(float(match[1])*(1024**2 if match[2]=='M' else 1024**3)),
            'memory_pressure_level':int(pressure),'internal_free_bytes':shutil.disk_usage(c.ROOT).free,
            'swap_raw':swap,'load_average':os.getloadavg()}

def invalid_reason(before,after):
    reasons=[]
    if max(before['memory_pressure_level'],after['memory_pressure_level'])>=4:reasons.append('critical_OS_memory_pressure')
    if after['swap_used_bytes']-before['swap_used_bytes']>256*1024**2:reasons.append('swap_growth_above256MiB')
    if min(before['internal_free_bytes'],after['internal_free_bytes'])<4*c.GIB:reasons.append('disk_reserve_below4GiB')
    return reasons

class EnvironmentTrace:
    """OS-only sampler, equal .25s policy for every method; not an allocator peak."""
    def __init__(self):self.records=[];self.errors=[];self.context={};self.stop=threading.Event()
    def mark(self,**context):
        self.context=context;self.records.append({**environment(),**context})
    def __enter__(self):
        self.mark(stage='block_start')
        def sample():
            while not self.stop.wait(.25):
                context=dict(self.context)
                try:self.records.append({**environment(),**context,'sample_kind':'periodic_OS_only'})
                except BaseException as error:self.errors.append(repr(error));break
        self.thread=threading.Thread(target=sample,daemon=True);self.thread.start();return self
    def __exit__(self,*unused):
        self.stop.set();self.thread.join(timeout=12);c.require(not self.thread.is_alive(),'Environment sampler did not stop')
        self.mark(stage='block_end')
    def reasons(self):
        first=self.records[0];out=set()
        for row in self.records:out.update(invalid_reason(first,row))
        if self.errors:out.add('environment_observation_failed')
        return sorted(out)

def rotation_index(rep,document_index,document_count,method_count,n_index=0):
    return (rep*document_count+document_index+n_index)%method_count

def assert_balanced_orders(method_count):
    for documents,repetitions,n_values in [(8,4,(0,1)),(32,2,(0,))]:
        for n_index in n_values:
            counts=[[0]*method_count for _ in range(method_count)]
            for rep in range(repetitions):
                for doc in range(documents):
                    rotation=rotation_index(rep,doc,documents,method_count,n_index)
                    for pos in range(method_count):counts[(rotation+pos)%method_count][pos]+=1
            c.require(all(max(row)-min(row)<=1 for row in counts),'Cost method-position order is unbalanced')

def checked_generation(job,spec):
    value=c.load(spec['generation']['path'])
    c.require(value['source_sha256']==job.cfg['input_pins']['source_cases']['sha256'] and
              value['prompt_sha256']==job.cfg['input_pins']['prompt']['sha256'] and value['max_new_tokens']==64,
              'Quality reference has different population/prompt/cap')
    for key in ('checkpoint','output','generation_code','input_identity','frozen_verification'):
        c.require(c.sha(c.path(value[key]['path']))==value[key]['sha256'],'Quality reference changed: '+key)
    c.require(value['checkpoint']==spec['checkpoint'],'Cost/reference checkpoint mismatch')
    if spec['mode']=='mapper':
        parent=c.load(spec['generation_parent']['path'])
        c.require(parent['status']=='complete' and parent['exit_code']==0 and
                  parent['summary_sha256']==value['frozen_verification']['sha256'],'Quality generation parent not accepted')
    expected={r['case_id']:r for r in value['records']}
    c.require(len(expected)==135 and set(expected)=={r['example_id'] for r in job.data['dev']},'Incomplete quality reference')
    c.require(c.load(value['output']['path'])['records']==value['records'],'Quality output mismatch')
    return expected

def main():
    with Job() as job:
        # Cold startup is explicitly outside warm timings. The first load is
        # timed as a combined model-pair preparation, including loader checks.
        start=time.perf_counter();a,b,tokenizer=job.load_models();cold_pair_seconds=time.perf_counter()-start
        import torch
        import cis6200_llm_research.handoff.architecture_routed_lazy as implementation
        from metal_direct_lazy_reader import MetalDirectLazyAttention
        from baseline_quality_cost.cost_work import Work,workload,synchronize
        cfg=job.cfg;specs={v['id']:v for v in cfg['participants']};c.require(len(specs)==len(cfg['participants']),'Duplicate cost participant')
        expected={key:checked_generation(job,value) for key,value in specs.items()}
        panel=c.load(cfg['cost_panel']['path']);c.require(panel['controlled_repetitions']==4 and panel['natural_repetitions']==2 and
            panel['questions_per_document']==[1,4] and panel['order_seed']==62003021,'Cost matrix changed')
        rows={r['example_id']:r for r in job.data['dev']};bydoc={}
        for row in rows.values():bydoc.setdefault(row['document_id'],[]).append(row)
        c.require(len(panel['documents'])==8 and len({d['document_id'] for d in panel['documents']})==8 and
            len(bydoc)==32 and all(len(d['question_ids'])==4 and len(set(d['question_ids']))==4 for d in panel['documents']),
            'Controlled/natural panel size differs from64/64block acceptance')
        for values in bydoc.values():values.sort(key=lambda r:r['example_id'])
        order=sorted(specs);random.Random(62003021).shuffle(order);assert_balanced_orders(len(order))
        direct=MetalDirectLazyAttention();original=implementation.lazy_affine_attention
        implementation.lazy_affine_attention=direct;blocks=[];warm=[]
        try:
            with torch.no_grad():
                # Per-method warmup uses a source-selected longest dev prefix
                # and longest suffix; its outputs are never quality evidence.
                longest=max(rows.values(),key=lambda r:(len(r['prefix_ids']),r['example_id']))
                suffix_row=max(rows.values(),key=lambda r:(len(r['suffix_ids']),r['example_id']))
                warm_row={**longest,'suffix_ids':suffix_row['suffix_ids'],'gold_ids':[4]*64}
                for key in order:
                    job.check();load_started=time.perf_counter();work=Work(job,specs[key],a,b,tokenizer,direct);synchronize(b.device)
                    load_seconds=time.perf_counter()-load_started;start=time.perf_counter()
                    workload(work,[warm_row],'full-pipeline',True);synchronize(b.device)
                    warm.append({'id':key,'kernel_warmup_seconds':time.perf_counter()-start,'outputs_discarded':True,
                        'fresh_adapter_instance_load_including_integrity_seconds':load_seconds,
                        'filesystem_cache_warmth':'uncontrolled; not an OS-cold read guarantee'})
                    # Actual checkpoint-specific parity on the exact two gate
                    # questions, including free question prefill+decode.
                    parity=[]
                    for case in job.modelcfg['native_gate_case_ids']:
                        record=workload(work,[c.strip_generation(rows[case])],'full-pipeline',False)['records'][0]
                        c.require(record['token_ids']==expected[key][case]['token_ids'] and record['answer']==expected[key][case]['answer'],
                                  'Cost/quality free-generation parity failed: '+key+'/'+case)
                        parity.append(case)
                    work.verify();job.event('cost_warmup_and_parity_passed',method_id=key,cases=parity)
                    del work;gc.collect();torch.mps.empty_cache()
                c.write(job.attempt/'warmups.json',{'cold_pair_startup_seconds':cold_pair_seconds,
                    'scope':'Loader/model pins and native gate included; not isolated B-only weight load; excluded from warm handoff',
                    'kernel_warmups':warm,'initial_reader_stats':dict(direct.stats),
                    'warmup_scope':'Longest prefix/suffix fixed64 and exact sentinel warmups; shape-specific first-use work may remain in retained timings; all prescribed repetitions retained'})
                plans=[]
                for rep in range(4):
                    for doc_index,document in enumerate(panel['documents']):
                        for n_index,n in enumerate((1,4)):
                            plans.append(('controlled',rep,doc_index,n_index,document['document_id'],
                                          [rows[i] for i in document['question_ids'][:n]]))
                for rep in range(2):
                    for doc_index,doc_id in enumerate(sorted(bydoc)):
                        plans.append(('natural',rep,doc_index,0,doc_id,[c.strip_generation(r) for r in bydoc[doc_id]]))
                c.write(job.attempt/'order.json',{'base_order':order,'seed':62003021,
                    'rotation':'(rep*document_count+document_index+N_index)%methods; balanced separately by controlledN/natural; all-positioncounts differ<=1',
                    'blocks':[{'mode':p[0],'rep':p[1],'doc_index':p[2],'n_index':p[3],'document_id':p[4],
                               'question_ids':[r['example_id'] for r in p[5]]} for p in plans]})
                selected=cfg['block_indices']
                c.require(selected==sorted(set(selected)) and selected and all(type(i) is int and 0<=i<len(plans) for i in selected),
                          'Invalid predeclared cost block subset')
                for block_index,(mode,rep,doc_index,n_index,doc_id,group) in enumerate(plans):
                    if block_index not in selected:continue
                    rotation=rotation_index(rep,doc_index,8 if mode=='controlled' else 32,len(order),n_index)
                    sequence=order[rotation:]+order[:rotation]
                    for retry in range(2):
                        job.check();measurements=[]
                        with EnvironmentTrace() as trace:
                            for key in sequence:
                                job.check();trace.mark(method_id=key,stage='before_adapter_load')
                                work=Work(job,specs[key],a,b,tokenizer,direct)
                                trace.mark(method_id=key,stage='after_adapter_load_before_serving')
                                boundaries=('required-source','full-pipeline','prepared-state') if mode=='controlled' else ('full-pipeline',)
                                for boundary in boundaries:
                                    trace.mark(method_id=key,stage='before_serving_workload',boundary=boundary)
                                    result=workload(work,group,boundary,mode=='controlled')
                                    trace.mark(method_id=key,stage='after_serving_workload',boundary=boundary)
                                    if mode=='natural':
                                        for record in result['records']:
                                            wanted=expected[key][record['case_id']]
                                            c.require(record['token_ids']==wanted['token_ids'] and record['answer']==wanted['answer'],
                                                      'Natural timing changed accepted quality output')
                                    measurements.append(result)
                                trace.mark(method_id=key,stage='before_integrity_verification');work.verify()
                                trace.mark(method_id=key,stage='after_integrity_verification');del work;gc.collect();torch.mps.empty_cache()
                        before,after=trace.records[0],trace.records[-1];reasons=trace.reasons()
                        result={'block':block_index,'mode':mode,'rep':rep,'document_id':doc_id,'questions':len(group),
                            'retry':retry,'method_order':sequence,'environment_before':before,'environment_after':after,
                            'valid_environment':not reasons,'invalid_reasons':reasons,'measurements':measurements}
                        result.update(environment_trace=trace.records,environment_trace_errors=trace.errors,
                            environment_sampling='Boundary snapshots plus .25s OS-only sampling; subinterval events shorter than resolution may be missed')
                        file=job.attempt/'blocks'/f'{block_index:03d}-retry{retry}.json';c.write(file,result)
                        blocks.append(internal_ref(file));job.event('paired_cost_block',block=block_index,of=len(plans),mode=mode,
                            document_id=doc_id,retry=retry,valid_environment=not reasons,invalid_reasons=reasons)
                        if not reasons:break
                        c.require(retry==0,'Paired cost block failed both attempts; preserve method/resource limitation for review')
                c.require(direct.stats['pack_fallback_calls']==0,'Lazy fallback occurred')
        finally:
            implementation.lazy_affine_attention=original;direct.clear()
        job.finish(blocks=blocks,participants=list(specs),global_matrix_blocks=128,executed_global_block_indices=selected,
            controlled_block_count=sum(plans[i][0]=='controlled' for i in selected),natural_block_count=sum(plans[i][0]=='natural' for i in selected),
            controlled_repetitions=4,natural_repetitions=2,questions=135,reader_fallbacks=direct.stats['pack_fallback_calls'],
            completion_scope='Only declared block subset; full matrix requires accepted complementary subset and aggregate coverage check',
            metric='Synchronized whole TTFT and sequential decode intervals; paired document blocks',
            memory_scope='Logical unique storage and allocator snapshots; no exact-peak claim; standalone B-only control pending')

if __name__=='__main__':main()
