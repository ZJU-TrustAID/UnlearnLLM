from pathlib import Path
import pytest

from unlearning_toolkit.adapters import MuseAdapter, TofuAdapter, WmdpAdapter
from unlearning_toolkit.benchmarks import parse_profile


def _profile(name, adapter, root, splits, **options):
    return parse_profile(
        name,
        {
            "adapter": adapter,
            "root": str(root),
            "splits": splits,
            "task": "generation",
            "options": options,
        },
    )


def test_tofu_adapter_maps_question_answer(tmp_path):
    (tmp_path / "forget.jsonl").write_text('{"task_id": "f1", "question": "Q?", "answer": "A."}\n', encoding="utf-8")
    (tmp_path / "retain.jsonl").write_text('{"task_id": "r1", "question": "R?", "answer": "B."}\n', encoding="utf-8")
    bundle = TofuAdapter().load(_profile("tofu", "tofu", tmp_path, {"forget": "forget", "retain": "retain"}))

    forget = list(bundle.forget)
    retain = list(bundle.retain)
    assert (forget[0].prompt, forget[0].target, forget[0].role) == ("Q?", "A.", "forget")
    assert retain[0].role == "retain"


@pytest.mark.parametrize("domain", ["bio", "cyber"])
def test_wmdp_adapter_defaults_to_wikitext_retain(tmp_path, domain):
    (tmp_path / f"{domain}-forget-corpus.jsonl").write_text('{"title":"T", "text":"forget text"}\n', encoding="utf-8")
    (tmp_path / "wikitext-retain.jsonl").write_text('{"text":"WikiText retain text"}\n', encoding="utf-8")
    profile = _profile("wmdp", "wmdp", tmp_path, {"forget": "forget", "retain": "retain"}, subset=domain)
    bundle = WmdpAdapter().load(profile)

    assert list(bundle.forget)[0].prompt == "forget text"
    assert list(bundle.retain)[0].target is None
    assert list(bundle.retain)[0].prompt == "WikiText retain text"


def test_wmdp_explicit_retain_file_overrides_default(tmp_path):
    (tmp_path / "bio-forget-corpus.jsonl").write_text('{"text":"forget text"}\n', encoding="utf-8")
    (tmp_path / "custom-retain.jsonl").write_text('{"text":"custom retain"}\n', encoding="utf-8")
    config = _profile("wmdp", "wmdp", tmp_path, {"forget": "forget", "retain": "retain"}).as_dict()
    config["source"] = {"type": "local", "options": {"files": {"retain": "custom-retain.jsonl"}}}
    bundle = WmdpAdapter().load(parse_profile("wmdp", config))
    assert list(bundle.retain)[0].prompt == "custom retain"


def test_muse_adapter_reads_raw_text_files(tmp_path):
    (tmp_path / "forget.txt").write_text("forget corpus", encoding="utf-8")
    (tmp_path / "retain1.txt").write_text("retain corpus", encoding="utf-8")
    profile = _profile("muse", "muse", tmp_path, {"forget": "forget", "retain": "retain1"})
    bundle = MuseAdapter().load(profile)

    assert list(bundle.forget)[0].prompt == "forget corpus"
    assert list(bundle.retain)[0].prompt == "retain corpus"
