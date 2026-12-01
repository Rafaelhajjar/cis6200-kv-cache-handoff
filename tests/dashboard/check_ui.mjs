// Exercise browser-side rendering with a tiny DOM stub and offline fixture data.
// This executes only our local JavaScript; no browser, network or model runner.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
const html = fs.readFileSync(new URL('../../dashboard/index.html', import.meta.url), 'utf8');
const elements = new Map();
const values = new Map();
const input = name => {if(!values.has(name)) values.set(name,{value:''});return values.get(name)};
const submitButtons = [{disabled:false},{disabled:false}];
const element = id => {
  if (!elements.has(id)) elements.set(id, {innerHTML:'', textContent:'', hidden:false, listeners:{},
    classList:{add(){},remove(){}}, addEventListener(event, callback){this.listeners[event]=callback;},
    elements:{namedItem:input},reset(){for(const value of values.values())value.value='';input('kind').value='training'},
    focus(){},showModal(){this.open=true},close(){this.open=false},querySelectorAll(){return submitButtons}});
  return elements.get(id);
};
const rows = ['native','cfm','no_context'].map((method,i)=>({method,f1:[.8,.5,.2][i],em:[.6,.3,0][i],
  examples:4,documents:2,seconds:.25,gflops:3,recovered:[1,.5,0][i]}));
const base = {source:'Qwen/Qwen3-0.6B',target:'Qwen/Qwen3-1.7B',fidelity:'CPU fixture',
  methods:[],stages:[],events:[],artifacts:[],jobs:[]};
const data = {generated_at:new Date().toISOString(),backlog:[{id:'test',title:'<unsafe>',status:'planned',question:'A question'}],
  runs:[{...base,id:'pending',name:'Training',status:'running',predictions:0,expected_predictions:12,rankings:[]},
        {...base,id:'done',name:'Completed',status:'complete',predictions:12,expected_predictions:12,
         rankings:[{cell:'qa/natural',paired_examples:4,observed_examples:4,rows}]}]};
let request=0,submitted=null;
const context = {document:{querySelector:element,hidden:false},setInterval(){},AbortSignal,
  crypto:{randomUUID:()=>`request-${++request}`},
  FormData:class{*[Symbol.iterator](){for(const [key,value] of values)yield[key,value.value]}},
  fetch:async(url,options)=>{if(options?.method==='POST'){submitted=JSON.parse(options.body);return{ok:true,json:async()=>({entry:{id:submitted.id||'user-added',title:submitted.title,kind:submitted.kind,question:submitted.question,created_by:'user',priority:2,status:submitted.queue?'queued':'draft',enabled:submitted.queue,command:submitted.command?submitted.command.split(' '):undefined,complete_when:submitted.completion_file?[{path:submitted.completion_file}]:[]}})}}return{ok:true,json:async()=>data}}};
vm.createContext(context);
vm.runInContext(html.split('<script>')[1].split('</script>')[0],context);
await new Promise(resolve=>setImmediate(resolve));
assert.match(element('#progress').innerHTML,/running/);
assert.match(element('#ranking').innerHTML,/No paired results/);
assert.match(element('#backlog').innerHTML,/&lt;unsafe&gt;/);
element('#run').listeners.change({target:{value:'done'}});
assert.match(element('#ranking').innerHTML,/80.0%/);
assert.match(element('#ranking').innerHTML,/50.0%/);
assert.match(element('#ranking').innerHTML,/4 paired examples/);
assert.match(element('#ranking').innerHTML,/<table>/);
element('#add-run').listeners.click();
assert.equal(element('#run-dialog').open,true);
input('title').value='My own experiment';
input('question').value='A test I chose';
await element('#new-run-form').listeners.submit({preventDefault(){},submitter:{value:'draft'}});
assert.equal(submitted.queue,false);
assert.equal(element('#run-dialog').open,false);
assert.match(element('#backlog').innerHTML,/My own experiment/);
assert.match(element('#backlog').innerHTML,/Edit draft/);
element('#backlog').listeners.click({target:{closest:()=>({dataset:{edit:'user-added'}})}});
input('command').value='python3 scripts/evaluate.py';
input('completion_file').value='results/my-eval/summary.json';
await element('#new-run-form').listeners.submit({preventDefault(){},submitter:{value:'queue'}});
assert.equal(submitted.id,'user-added');
assert.equal(submitted.queue,true);
assert.match(element('#saved-message').textContent,/Run queued/);
console.log('UI checks passed: run switching, paired ranking, escaped content, saving a draft, editing and queuing it.');
