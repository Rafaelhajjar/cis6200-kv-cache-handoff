"""Tokenizer-only question-conditional two-fact retrieval diagnostic panel.

Two questions share byte-identical document/chat prefixes but require different
codes. This script never loads a language model, reads reserved final-test rows,
trains, evaluates, or changes existing single-fact data.
"""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
import string
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from cis6200_llm_research.handoff.data import audit
from autoresearch_qa_data import (
    FILLER,LENGTHS,TOKENIZER_REVISION,digest,finish_row,evidence_positions,
    write_manifest,write_json,
)

DEFAULT_EXCLUSIONS=(
    "results/comparisons/20261104-initial-baselines-calibration6144/evaluation-examples.jsonl",
    "results/comparisons/20261104-initial-baselines-calibration6144/training-examples.json",
    "results/qa-gates/20261124-routed-lazy-gold-qa/examples.json",
    "results/autoresearch/20261128-qa-interface/data/synthetic.jsonl",
    "results/autoresearch/20261128-qa-interface/data/natural.jsonl",
)


def read_used_rows(paths,tokenizer=None):
    """Explicit already-used manifests only; final holdout is never opened."""
    rows=[];provenance={}
    for path in paths:
        path=Path(path);raw=path.read_bytes();text=raw.decode()
        if path.suffix==".json":
            values=json.loads(text)
            if isinstance(values,dict):
                values=([row for key in ("fit","validation") for row in values.get(key,[])]
                        if "fit" in values or "validation" in values else [values])
        else:
            values=[json.loads(line) for line in text.splitlines() if line.strip()]
        if not isinstance(values,list):
            raise ValueError("Expected a list or JSONL used-data manifest")
        if any(row.get("split")=="test" for row in values):
            raise ValueError("Exclusion manifest contains final-test rows")
        rows.extend(values)
        provenance[str(path.resolve())]=dict(sha256=hashlib.sha256(raw).hexdigest(),rows=len(values))
    codes=set();projects=set();contexts=set();documents=set()
    for row in rows:
        text="\n".join(str(row.get(k,"")) for k in ("context_text","question","fact"))
        if tokenizer is not None:
            # Historical calibration snapshots retain IDs, not source text.
            for key in ("prefix_ids","query_ids","continuation_ids"):
                if row.get(key):text+="\n"+tokenizer.decode(row[key],skip_special_tokens=False)
        codes.update(re.findall(r"(?<!\d)\d{8}(?!\d)",text))
        for answer in row.get("answers",[row.get("answer","")]):
            if re.fullmatch(r"\d{8}",answer):
                codes.add(answer)
        # Exclude any prior alphabetic word, a stricter condition than names.
        projects.update(word.upper() for word in re.findall(r"\b[A-Za-z]{4,}\b",text))
        for key in ("project","target_project","distractor_project"):
            if row.get(key):projects.add(row[key])
        if row.get("context_sha256"):contexts.add(row["context_sha256"])
        if row.get("context_text"):contexts.add(digest(row["context_text"]))
        if row.get("document_id"):documents.add(row["document_id"])
    return dict(codes=codes,projects=projects,context_hashes=contexts,document_ids=documents,
                provenance=provenance)


def build_rows(tokenizer,families=8,seed=62002891,lengths=LENGTHS,
               forbidden_codes=(),forbidden_projects=()):
    if families<2 or families%2:
        raise ValueError("An even positive number of at least two families is required for order balance")
    if len(set(lengths))!=len(lengths):
        raise ValueError("Duplicate lengths")
    used_codes=set(forbidden_codes);used_projects=set(forbidden_projects);rows=[]
    for i in range(families):
        doc=f"autoresearch-multifact-{seed}-{i:03d}"
        rng=random.Random(doc)
        projects=[];codes=[]
        for j in range(2):
            project="".join(rng.choices(string.ascii_uppercase,k=8))
            while project in used_projects:
                project="".join(rng.choices(string.ascii_uppercase,k=8))
            used_projects.add(project);projects.append(project)
            code=str(rng.randrange(10000000,100000000))
            while code in used_codes or (codes and code[0]==codes[0][0]):
                code=str(rng.randrange(10000000,100000000))
            used_codes.add(code);codes.append(code)
        # Alternate which project identity appears earlier in the shared document.
        order=[0,1] if i%2==0 else [1,0]
        fractions=(.15,.85) if (i//2)%2==0 else (.25,.75)
        facts=[f"The access code for project {project} is {code}.\n" for project,code in zip(projects,codes)]
        question_order=[0,1] if (i//2)%2==0 else [1,0]
        for length in lengths:
            available=length-sum(len(tokenizer.encode(f,add_special_tokens=False)) for f in facts)-8
            if available<2:
                raise ValueError("Document budget cannot contain two facts")
            filler=tokenizer.encode(FILLER*(length//10+1),add_special_tokens=False)[:available]
            first,second=[int(len(filler)*fraction) for fraction in fractions]
            context=(tokenizer.decode(filler[:first])+"\n"+facts[order[0]]+
                     tokenizer.decode(filler[first:second])+"\n"+facts[order[1]]+
                     tokenizer.decode(filler[second:]))
            for j in question_order:
                other=1-j;ordinal=order.index(j)
                example_id=f"{doc}-{length}-q{j}"
                row=finish_row(tokenizer,dict(example_id=example_id,document_id=doc,
                    source_name="synthetic_debug",source_revision="autoresearch_multifact_v1",
                    split="diagnostic",context_text=context,
                    question=f"What is the access code for project {projects[j]}?",
                    answers=[codes[j]],answerable=True,support_annotation=facts[j].strip(),
                    length_variant=length,evidence_position=fractions[ordinal],
                    construction_seed=seed,distractor_document_ids=[],
                    target_project=projects[j],distractor_project=projects[other],
                    target_fact_index=j,document_fact_order=[projects[k] for k in order],
                    target_fact_order=ordinal,question_order=question_order.index(j),
                    question_pair_id=f"{doc}-{length}",
                    paired_question_example_id=f"{doc}-{length}-q{other}",
                    expected_answer=codes[j],counterfactual_wrong_code=codes[other],
                    wrong_code_semantics="Code actually present for the other project; document unchanged.",
                    distractor_evidence_position=fractions[order.index(other)],
                    all_project_codes=dict(zip(projects,codes)),
                    diagnostic_only=True))
                row["distractor_evidence_positions"]=evidence_positions(tokenizer,row["prefix_ids"],facts[other].strip())
                row["prefix_token_sha256"]=digest(json.dumps(row["prefix_ids"]))
                if row["context_token_count"]>length:
                    raise ValueError("Document exceeds declared token budget")
                rows.append(row)
    validate_rows(rows,lengths)
    return rows


def validate_rows(rows,lengths=LENGTHS):
    audit(rows);families=defaultdict(list);pairs=defaultdict(list)
    if not rows or any(r["split"]!="diagnostic" for r in rows):
        raise ValueError("All multifactual rows must remain diagnostic")
    for row in rows:
        families[row["document_id"]].append(row);pairs[row["question_pair_id"]].append(row)
        if row["answer"]!=row["expected_answer"] or row["answers"]!=[row["answer"]]:
            raise ValueError("Expected answer mismatch")
        if row["context_text"].count(row["answer"])!=1 or row["context_text"].count(row["counterfactual_wrong_code"])!=1:
            raise ValueError("Each distinct project code must occur once")
        if row["answer"] in row["question"] or row["counterfactual_wrong_code"] in row["question"]:
            raise ValueError("Question contains an answer code")
        if not row["evidence_positions"] or not row["distractor_evidence_positions"]:
            raise ValueError("Missing evidence alignment")
        if set(row["evidence_positions"])&set(row["distractor_evidence_positions"]):
            raise ValueError("Facts overlap")
        if row["prefix_token_sha256"]!=digest(json.dumps(row["prefix_ids"])):
            raise ValueError("Prefix token hash differs")
    all_codes=[];all_projects=[]
    for doc,group in families.items():
        if len(group)!=2*len(lengths) or Counter(r["length_variant"] for r in group)!=Counter({n:2 for n in lengths}):
            raise ValueError("Missing length/question variant")
        codes={r["answer"] for r in group};projects={r["target_project"] for r in group}
        if len(codes)!=2 or len(projects)!=2 or not all(r["all_project_codes"][r["target_project"]]==r["answer"] for r in group):
            raise ValueError("Family facts differ")
        if len({code[0] for code in codes})!=2:
            raise ValueError("First digits must distinguish the two answers")
        all_codes.extend(codes);all_projects.extend(projects)
    if len(all_codes)!=len(set(all_codes)) or len(all_projects)!=len(set(all_projects)):
        raise ValueError("Code/project reuse between families")
    for pair,group in pairs.items():
        if len(group)!=2:
            raise ValueError("Each prefix needs two questions")
        a,b=group
        if a["prefix_ids"]!=b["prefix_ids"] or a["context_text"]!=b["context_text"]:
            raise ValueError("Question pair changed the document prefix")
        if a["suffix_ids"]==b["suffix_ids"] or a["answer"]==b["answer"]:
            raise ValueError("Questions must request different answers")
        if a["counterfactual_wrong_code"]!=b["answer"] or b["counterfactual_wrong_code"]!=a["answer"]:
            raise ValueError("Wrong-code labels are not paired")
        if a["paired_question_example_id"]!=b["example_id"] or b["paired_question_example_id"]!=a["example_id"]:
            raise ValueError("Paired question IDs differ")
        if {a["target_fact_order"],b["target_fact_order"]}!={0,1}:
            raise ValueError("Both fact positions must be queried")
    return dict(examples=len(rows),document_families=len(families),distinct_prefixes=len(pairs),
                distinct_codes=len(all_codes),distinct_projects=len(all_projects),
                relevant_fact_order=dict(Counter(str(r["target_fact_order"]) for r in rows)),
                relevant_relative_positions=dict(Counter(str(r["evidence_position"]) for r in rows)))


def prepare(tokenizer,output,paths,families=8,seed=62002891):
    output=Path(output);exclusions=read_used_rows(paths,tokenizer)
    rows=build_rows(tokenizer,families,seed,forbidden_codes=exclusions["codes"],forbidden_projects=exclusions["projects"])
    if {r["document_id"] for r in rows}&exclusions["document_ids"]:
        raise ValueError("Used document IDs overlap")
    if {r["context_sha256"] for r in rows}&exclusions["context_hashes"]:
        raise ValueError("Used context hashes overlap")
    report=validate_rows(rows)
    report.update(seed=seed,lengths=list(LENGTHS),tokenizer_revision=TOKENIZER_REVISION,
        diagnostic_only=True,training_examples=0,no_model_forward=True,final_holdout_used=False,
        final_holdout_exclusion="Not opened; exclusion is restricted to previously used training/development manifests.",
        excluded_codes=len(exclusions["codes"]),excluded_projects=len(exclusions["projects"]),
        exclusions=exclusions["provenance"],manifest=write_manifest(output/"examples.jsonl",rows))
    pairs=[]
    for row in rows:
        if row["question_order"]==0:
            pairs.append(dict(question_pair_id=row["question_pair_id"],document_id=row["document_id"],
                length_variant=row["length_variant"],prefix_token_sha256=row["prefix_token_sha256"],
                question_example_ids=[row["example_id"],row["paired_question_example_id"]],
                projects_and_codes=row["all_project_codes"]))
    write_json(output/"pairs.json",pairs)
    write_json(output/"preparation.json",report)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",default="results/autoresearch/20261128-qa-interface/multifact-data")
    parser.add_argument("--families",type=int,default=8)
    parser.add_argument("--seed",type=int,default=62002891)
    parser.add_argument("--tokenizer",default=str(ROOT/"results/comparisons/20261104-initial-baselines-calibration6144/input-snapshot/models/target"))
    args=parser.parse_args()
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(args.tokenizer,local_files_only=True)
    report=prepare(tokenizer,ROOT/args.output,[ROOT/p for p in DEFAULT_EXCLUSIONS],args.families,args.seed)
    print(json.dumps(report,indent=2,sort_keys=True))


if __name__=="__main__":
    main()

