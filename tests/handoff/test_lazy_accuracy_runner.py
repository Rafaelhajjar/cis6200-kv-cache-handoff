"""CPU-only boundaries; no model construction, inference, fitting or Metal."""
import importlib.util
import json
from pathlib import Path
import sys

import pytest

PROJECT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("lazy_accuracy_runner", PROJECT / "scripts/run_lazy_accuracy.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def row(doc, question, split="train", prefix=None):
    return dict(document_id=doc, example_id=doc + "-q" + str(question), split=split,
                answerable=True, prefix_ids=prefix or [ord(doc[0]), question + 10],
                suffix_ids=[3, 4], gold_ids=[5, 99], answers=["answer"])


def test_rounds_balance_documents_despite_unequal_question_counts():
    rows = [row("a", 0)] + [row("b", i) for i in range(25)] + [row("c", i) for i in range(2)]
    schedule = runner.document_order(rows, 720, 123)
    counts = {doc: 0 for doc in "abc"}
    for index, example in enumerate(schedule):
        counts[example["document_id"]] += 1
        assert max(counts.values()) - min(counts.values()) <= 1
        if (index + 1) % 3 == 0:
            assert len(set(counts.values())) == 1
    assert counts == {"a": 240, "b": 240, "c": 240}


def test_question_cycles_cover_each_documents_questions_before_repeating():
    rows = [row("a", i) for i in range(7)] + [row("b", i) for i in range(3)]
    schedule = runner.document_order(rows, 100, 123)
    for doc, n in (("a", 7), ("b", 3)):
        ids = [r["example_id"] for r in schedule if r["document_id"] == doc]
        for start in range(0, len(ids) - n + 1, n):
            assert len(set(ids[start:start + n])) == n


def test_schedule_is_reproducible_and_independent_of_manifest_order():
    rows = [row(doc, i) for doc in "abcdef" for i in range(3)]
    first = runner.document_order(rows, 55, 62002911)
    assert first == runner.document_order(list(reversed(rows)), 55, 62002911)
    assert first != runner.document_order(rows, 55, 62002912)
    assert runner.document_order(rows, 0, 12) == []
    with pytest.raises(ValueError, match="720"):
        runner.document_order(rows, 721, 12)


def make_guard(tmp_path, train, dev, denied=None):
    base = tmp_path / runner.CAMPAIGN
    base.mkdir(parents=True)
    for name, examples in (("train", train), ("dev", dev)):
        (base / (name + ".jsonl")).write_text("".join(json.dumps(r) + "\n" for r in examples))
    sealed = base / "sealed" / "test.jsonl"
    sealed.parent.mkdir()
    sealed.write_text("THIS SEALED PAYLOAD MUST NEVER BE OPENED")
    forbidden = dict(paths=[str(sealed.relative_to(tmp_path))], document_ids=["sealed-doc"],
                     example_ids=["sealed-q"], family_ids=["sealed-family"], context_sha256=["sealed-context"])
    forbidden.update(denied or {})
    guard = dict(allowed={name: dict(path=str((base / (name + ".jsonl")).relative_to(tmp_path)),
                                   sha256=runner.sha(base / (name + ".jsonl"))) for name in ("train", "dev")},
                 denied=forbidden)
    path = base / "TRAINER-GUARD.json"
    path.write_text(json.dumps(guard))
    return dict(guard=dict(path=str(path.relative_to(tmp_path)), sha256=runner.sha(path))), sealed


def test_manifest_guard_never_opens_sealed_test(tmp_path, monkeypatch):
    config, sealed = make_guard(tmp_path, [row("a", 1)], [row("b", 1, "validation")])
    original = Path.open
    def watched(path, *args, **kwargs):
        assert path.resolve() != sealed.resolve(), "sealed payload was opened"
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, "open", watched)
    result, _ = runner.manifest_inputs(config, tmp_path)
    assert len(result["train"]) == len(result["dev"]) == 1


@pytest.mark.parametrize("field,value", [("document_id", "sealed-doc"), ("example_id", "sealed-q"),
                                        ("family_id", "sealed-family"), ("context_sha256", "sealed-context")])
def test_manifest_guard_rejects_any_sealed_identity(tmp_path, field, value):
    unsafe = row("a", 1)
    unsafe[field] = value
    config, _ = make_guard(tmp_path, [unsafe], [row("b", 1, "validation")])
    with pytest.raises(ValueError, match="Sealed test identity"):
        runner.manifest_inputs(config, tmp_path)


def test_manifest_guard_rejects_tampering_and_crosssplit_prefixes(tmp_path):
    config, _ = make_guard(tmp_path, [row("a", 1)], [row("b", 1, "validation", prefix=[97, 11])])
    with pytest.raises(ValueError, match="Identical source prefix"):
        runner.manifest_inputs(config, tmp_path)
    path = tmp_path / runner.CAMPAIGN / "train.jsonl"
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="Pinned file changed"):
        runner.manifest_inputs(config, tmp_path)


def test_guard_refuses_sealed_payload_as_allowed_before_open(tmp_path, monkeypatch):
    config, sealed = make_guard(tmp_path, [row("a", 1)], [row("b", 1, "validation")])
    guard_path = tmp_path / config["guard"]["path"]
    guard = json.loads(guard_path.read_text())
    guard["allowed"]["train"]["path"] = str(sealed.relative_to(tmp_path))
    guard_path.write_text(json.dumps(guard))
    config["guard"]["sha256"] = runner.sha(guard_path)
    original = Path.open
    def watched(path, *args, **kwargs):
        assert path.resolve() != sealed.resolve(), "sealed payload was opened"
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, "open", watched)
    with pytest.raises(ValueError, match="Sealed test payload"):
        runner.manifest_inputs(config, tmp_path)


def test_ce_or_best_cannot_choose_checkpoint():
    assert runner.checkpoint_name("warmstart") == 0
    assert runner.checkpoint_name("360") == 360
    assert runner.checkpoint_name("720") == 720
    for name in ("best", "ce", "120", "240", "480", "final", "../720"):
        with pytest.raises(ValueError, match="selection is forbidden"):
            runner.checkpoint_name(name)


def test_reader_restored_even_when_forward_raises():
    class Implementation:
        lazy_affine_attention = object()
    class Reader:
        cleared = False
        def clear(self):
            self.cleared = True
    implementation, active = Implementation(), Reader()
    original = implementation.lazy_affine_attention
    with pytest.raises(RuntimeError):
        with runner.installed_reader(implementation, active):
            assert implementation.lazy_affine_attention is active
            raise RuntimeError("failure in a forward")
    assert implementation.lazy_affine_attention is original
    assert active.cleared


def test_paths_cannot_escape_project_or_use_absolute_inputs(tmp_path):
    for path in ("../sealed/test.jsonl", str(tmp_path / "absolute")):
        with pytest.raises(ValueError, match="project-relative"):
            runner.project_path(path, tmp_path)
    (tmp_path / "escape").symlink_to(tmp_path.parent, target_is_directory=True)
    with pytest.raises(ValueError, match="escapes"):
        runner.project_path("escape/test", tmp_path)


def test_teacher_kl_means_all_answer_and_eos_positions_and_stops_teacher_gradient():
    # Tiny CPU tensors are mathematical loss tests, not an LM test or run.
    import torch
    student = torch.tensor([[[2.0, -1.0], [-1.0, 2.0]]], requires_grad=True)
    teacher = torch.tensor([[[0.25, 0.75], [0.8, 0.2]]], requires_grad=True)
    actual = runner.teacher_distribution_kl(student, teacher, torch)
    expected = (teacher.detach() * (teacher.detach().log() - student.log_softmax(-1))).sum(-1).mean()
    assert torch.allclose(actual, expected)
    # The second position represents the supplied EOS. Excluding it changes the objective.
    assert not torch.allclose(actual, (teacher.detach()[:, :1] *
                             (teacher.detach()[:, :1].log() - student[:, :1].log_softmax(-1))).sum())
    actual.backward()
    assert student.grad is not None and torch.isfinite(student.grad).all()
    assert teacher.grad is None
    with pytest.raises(ValueError, match="positions differ"):
        runner.teacher_distribution_kl(student, teacher[:, :1], torch)


def config_fixture():
    return dict(campaign_root=str(runner.CAMPAIGN), device="mps", dtype="float32",
                trials={"lazy_gold": dict(seed=62002911, learning_rate=1e-4,
                    objective=dict(name="gold", kl_weight=0.0, temperature=1.0))},
                training=dict(steps=720, gradient_clip=1.0, weight_decay=0.0,
                              cpu_cache_bytes=512 * 1024 ** 2, teacher_cpu_cache_bytes=512 * 1024 ** 2),
                evaluation=dict(max_new_tokens=64), checkpoint_selection="external_grounded_accuracy", prompt_sha256="a" * 64,
                parity=dict(max_abs_logit_error=2e-3, relative_l2=2e-5, argmax_exact=True),
                limits=dict(max_wall_seconds=7200, min_free_bytes=8 * runner.GIB,
                            campaign_bytes=int(4.5 * runner.GIB), pt_bytes=int(4.25 * runner.GIB)),
                code_pins={name: "not-opened" for name in runner.REQUIRED_CODE}, warmstart=dict(step=240),
                model_directories=dict(source="models/source", target="models/target"),
                model_files={"models/source/config.json": "not-opened", "models/target/config.json": "not-opened"})


def test_config_rejects_ce_selection_and_loosened_parity():
    config = config_fixture()
    runner.validate_config(config, verify_files=False)
    config["checkpoint_selection"] = "validation_ce"
    with pytest.raises(ValueError, match="externally graded"):
        runner.validate_config(config, verify_files=False)
    config["checkpoint_selection"] = "external_grounded_accuracy"
    config["parity"]["max_abs_logit_error"] = .01
    with pytest.raises(ValueError, match="parity gates"):
        runner.validate_config(config, verify_files=False)


def test_config_rejects_unanchored_or_wrongly_weighted_distillation():
    config = config_fixture()
    config["trials"]["lazy_gold"]["objective"] = dict(name="gold_plus_teacher_kl", kl_weight=.1, temperature=1.0)
    runner.validate_config(config, verify_files=False)
    config["trials"]["lazy_gold"]["objective"]["kl_weight"] = 1.0
    with pytest.raises(ValueError, match="gold CE anchor"):
        runner.validate_config(config, verify_files=False)


def test_capture_hooks_are_removed_when_probe_fails():
    from types import SimpleNamespace
    active = []
    class Hookable:
        def register(self, callback):
            active.append(callback)
            return SimpleNamespace(remove=lambda: active.remove(callback))
        register_forward_hook = register
        register_forward_pre_hook = register
    layer = Hookable()
    layer.self_attn = SimpleNamespace(q_norm=Hookable(), o_proj=Hookable())
    class BrokenBridge:
        def continue_logits(self, *args, **kwargs):
            assert len(active) == 3
            raise RuntimeError("intentional probe failure")
    with pytest.raises(RuntimeError, match="probe failure"):
        runner.first_answer_capture(BrokenBridge(), SimpleNamespace(model=SimpleNamespace(layers=[layer])),
                                    row("a", 1), object(), object())
    assert active == []
