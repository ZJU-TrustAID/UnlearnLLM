"""Teacher/reference handling: LoRA shares the student base via disable_adapter."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("transformers")

from transformers import LlamaConfig, LlamaForCausalLM  # noqa: E402

from unlearning_toolkit.runtime.reference import ReferenceModel, ReferenceModelError  # noqa: E402
from unlearning_toolkit.updates import LoraUpdate  # noqa: E402


def _tiny_model(seed: int = 0):
    torch.manual_seed(seed)
    config = LlamaConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=64,
    )
    return LlamaForCausalLM(config).eval()


def _lora_student():
    student = LoraUpdate().prepare(
        _tiny_model(),
        {"lora": {"rank": 4, "alpha": 8, "target_modules": ["q_proj", "v_proj"]}},
    )
    # Zero-initialized LoRA B would make student == teacher; perturb it so the
    # adapter-disabled path is actually distinguishable.
    with torch.no_grad():
        for name, parameter in student.named_parameters():
            if "lora_B" in name:
                parameter.normal_(0, 0.02)
    return student


def _spec(update_mode: str, *, requires_reference: bool = True, reference=None):
    raw = {
        "update": {"mode": update_mode},
        "method": {
            "name": "npo" if requires_reference else "ga",
            "requires_reference": requires_reference,
        },
        "model": {},
    }
    if reference is not None:
        raw["model"]["reference"] = reference
    return raw


def test_lora_teacher_shares_the_student_base():
    student = _lora_student()
    reference = ReferenceModel.from_spec(student, _spec("lora"))

    assert reference.enabled and reference.shared
    assert reference.model is student  # one base model, not two
    assert reference.describe() == "shared_base"

    trainable = sum(p.numel() for p in student.parameters() if p.requires_grad)
    total = sum(p.numel() for p in student.parameters())
    assert 0 < trainable < total

    ids = torch.randint(0, 128, (2, 8))
    student_logits = student(input_ids=ids).logits
    teacher_logits = reference.forward(input_ids=ids).logits

    with torch.no_grad(), student.disable_adapter():
        base_logits = student(input_ids=ids).logits

    assert torch.equal(teacher_logits, base_logits)
    assert not torch.allclose(teacher_logits, student_logits, atol=1e-5)
    assert teacher_logits.requires_grad is False


def test_teacher_pass_restores_student_adapters():
    student = _lora_student()
    reference = ReferenceModel.from_spec(student, _spec("lora"))
    ids = torch.randint(0, 128, (1, 6))

    before = student(input_ids=ids).logits
    reference.forward(input_ids=ids)
    after = student(input_ids=ids).logits

    assert torch.equal(before, after)


def test_full_update_reference_is_a_frozen_copy():
    student = _tiny_model()
    reference = ReferenceModel.from_spec(student, _spec("full"))

    assert reference.enabled and not reference.shared
    assert reference.model is not student
    assert all(not p.requires_grad for p in reference.model.parameters())

    ids = torch.randint(0, 128, (2, 8))
    assert torch.equal(reference.forward(input_ids=ids).logits, student(input_ids=ids).logits)


def test_path_mode_loads_separate_checkpoint(tmp_path):
    student = _tiny_model()
    student.save_pretrained(tmp_path)

    reference = ReferenceModel.from_spec(
        student, _spec("lora", reference={"mode": "path", "path": str(tmp_path)})
    )
    assert reference.enabled and not reference.shared
    assert reference.model is not student

    ids = torch.randint(0, 128, (2, 8))
    assert torch.allclose(
        reference.forward(input_ids=ids).logits, student(input_ids=ids).logits, atol=1e-5
    )


def test_optional_reference_is_not_built():
    reference = ReferenceModel.from_spec(_tiny_model(), _spec("full", requires_reference=False))

    assert not reference.enabled
    with pytest.raises(ReferenceModelError, match="No reference model"):
        reference.forward(input_ids=torch.zeros(1, 2, dtype=torch.long))


def test_none_reference_rejected_for_reference_method():
    with pytest.raises(ReferenceModelError, match="requires a reference model"):
        ReferenceModel.from_spec(_tiny_model(), _spec("full", reference={"mode": "none"}))


def test_lora_sharing_requires_peft_model():
    with pytest.raises(ReferenceModelError, match="PEFT"):
        ReferenceModel.from_spec(_tiny_model(), _spec("lora"))


def test_initial_model_native_local_uses_frozen_copy():
    student = _tiny_model()
    reference = ReferenceModel.from_spec(student, _spec("native_local"))
    assert reference.enabled and not reference.shared
    assert reference.model is not student
