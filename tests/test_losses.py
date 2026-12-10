import pytest

torch = pytest.importorskip("torch")

from unlearning_toolkit.losses import LossContext, build_loss


def test_ga_is_negative_cross_entropy():
    logits = torch.tensor([[2.0, 0.0], [0.0, 2.0]], requires_grad=True)
    tokens = torch.tensor([0, 1])
    ce = build_loss("ce", {}).compute(
        LossContext({"retain_student_logits": logits, "retain_tokens": tokens})
    ).value
    ga = build_loss("ga", {}).compute(
        LossContext({"forget_student_logits": logits, "forget_tokens": tokens})
    ).value
    assert torch.allclose(ga, -ce)


def test_me_uniform_kl_is_finite():
    logits = torch.randn(3, 7, requires_grad=True)
    result = build_loss("me", {}).compute(
        LossContext({
            "forget_student_logits": logits,
            "forget_position_mask": torch.tensor([True, False, True]),
        })
    )
    assert torch.isfinite(result.value)


def test_npo_matches_official_sequence_sum_loss_and_gradient():
    from types import SimpleNamespace
    import torch.nn.functional as F
    from unlearning_toolkit.engine.signals import CausalLMSignalBuilder

    # Oracle: licong-lin/negative-preference-optimization commit
    # 1207bbe9a1abf502bc2d7b43a0a467d9524b4036, TOFU/data_module.py:242
    # and TOFU/dataloader.py:254. Unequal lengths distinguish sum from mean.
    torch.manual_seed(123)
    logits = torch.randn(2, 6, 7, dtype=torch.float64, requires_grad=True)
    reference_logits = torch.randn(2, 6, 7, dtype=torch.float64)
    labels = torch.tensor([[-100, 1, 2, -100, -100, -100], [-100, -100, 3, 4, 5, 6]])
    class Student:
        def __call__(self, **kwargs):
            return SimpleNamespace(logits=logits)
    class Reference:
        def forward(self, **kwargs):
            return SimpleNamespace(logits=reference_logits)
    batch = {'input_ids':torch.zeros_like(labels),'labels':labels,'attention_mask':torch.ones_like(labels)}
    beta = .2
    term = build_loss('npo',{'params':{'beta':beta}})
    context = CausalLMSignalBuilder().build(Student(),Reference(),{'forget':batch},term.requirements,device=labels.device)
    actual = term.compute(LossContext(context)).value
    def official_batch_loss(output):
        return F.cross_entropy(output[..., :-1, :].float().transpose(-1,-2), labels[..., 1:], ignore_index=-100, reduction='none').sum(dim=-1)
    current, reference = official_batch_loss(logits), official_batch_loss(reference_logits)
    expected = -F.logsigmoid(beta*(current-reference)).mean()*2/beta
    assert torch.allclose(actual, expected)
    assert torch.allclose(torch.autograd.grad(actual,logits,retain_graph=True)[0],torch.autograd.grad(expected,logits)[0])
    counts = labels[:,1:].ne(-100).sum(dim=-1)
    assert torch.allclose(context['forget_nll'],current/counts)
    normalized_variant = -F.logsigmoid(beta*(current-reference)/counts).mean()*2/beta
    assert not torch.allclose(actual,normalized_variant)
    simnpo = build_loss('simnpo',{'params':{'beta':beta}}).compute(LossContext(context)).value
    assert torch.allclose(simnpo,-F.logsigmoid(beta*current/counts).mean()*2/beta)


@pytest.mark.parametrize('beta', [0.1, 1.0])
def test_dpo_matches_vlmun_sequence_sum_loss_and_gradients(beta):
    from types import SimpleNamespace
    import torch.nn.functional as F
    from unlearning_toolkit.engine.signals import CausalLMSignalBuilder

    # Reference: vlmun/behavior/unlearning/losses.py::DPOLoss and
    # trainers/utils/trainer_utils.py::sequence_nll. Use unequal answer lengths
    # so an accidental token mean cannot pass the loss/gradient comparison.
    torch.manual_seed(321)
    student_logits = [torch.randn(2, 6, 7, requires_grad=True) for _ in range(2)]
    reference_logits = [torch.randn(2, 6, 7) for _ in range(2)]
    labels = [
        torch.tensor([[-100, 1, 2, -100, -100, -100], [-100, -100, 3, 4, 5, 6]]),
        torch.tensor([[-100, -100, 2, 3, 4, -100], [-100, 5, -100, -100, -100, -100]]),
    ]

    class Student:
        def __call__(self, input_ids, **kwargs):
            return SimpleNamespace(logits=student_logits[int(input_ids[0, 0])])

    class Reference:
        def forward(self, input_ids, **kwargs):
            return SimpleNamespace(logits=reference_logits[int(input_ids[0, 0])])

    batches = {
        role: {'input_ids': torch.full_like(labels[index], index),
               'labels': labels[index], 'attention_mask': torch.ones_like(labels[index])}
        for index, role in enumerate(('forget', 'preferred'))
    }
    term = build_loss('dpo', {'params': {'beta': beta}})
    context = CausalLMSignalBuilder().build(Student(), Reference(), batches, term.requirements, device='cpu')
    actual = term.compute(LossContext(context)).value

    def reference_sequence_nll(logits, targets):
        shifted_labels = targets[:, 1:]
        answer_mask = shifted_labels.ne(-100)
        token_loss = F.cross_entropy(logits[:, :-1][answer_mask], shifted_labels[answer_mask], reduction='none')
        example_ids = torch.arange(targets.shape[0]).unsqueeze(1).expand_as(answer_mask)
        return torch.zeros(targets.shape[0]).scatter_add(0, example_ids[answer_mask], token_loss)

    current = [reference_sequence_nll(logits, targets) for logits, targets in zip(student_logits, labels)]
    reference = [reference_sequence_nll(logits, targets) for logits, targets in zip(reference_logits, labels)]
    current_ratio = -current[1] + current[0]
    reference_ratio = -reference[1] + reference[0]
    expected = -F.logsigmoid(beta * (current_ratio - reference_ratio)).mean()
    assert torch.allclose(actual, expected)
    actual_gradients = torch.autograd.grad(actual, student_logits, retain_graph=True)
    expected_gradients = torch.autograd.grad(expected, student_logits)
    for actual_gradient, expected_gradient in zip(actual_gradients, expected_gradients):
        assert torch.allclose(actual_gradient, expected_gradient, atol=1e-7)

    counts = [targets[:, 1:].ne(-100).sum(dim=-1) for targets in labels]
    mean_margin = (current[0] - reference[0]) / counts[0] - (current[1] - reference[1]) / counts[1]
    assert not torch.allclose(actual, -F.logsigmoid(beta * mean_margin).mean())
    assert not torch.allclose(actual, expected * (2 / beta))
    assert term.requirements.signals == frozenset({
        'forget_nll_sum', 'preferred_nll_sum',
        'reference_forget_nll_sum', 'reference_preferred_nll_sum',
    })
