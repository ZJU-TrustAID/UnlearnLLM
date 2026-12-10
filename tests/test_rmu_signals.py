import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from transformers import LlamaConfig, LlamaForCausalLM

from unlearning_toolkit.engine.signals import CausalLMSignalBuilder
from unlearning_toolkit.losses import LossContext, LossRequirements, build_loss
from unlearning_toolkit.runtime.reference import ReferenceModel
from unlearning_toolkit.updates import NativeLocalUpdate, resolve_rmu_layers


@pytest.fixture
def model_and_batch():
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(7)
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=9,
        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=16,
    )).eval()
    ids = torch.randint(0, 32, (2, 6))
    batch = {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": ids}
    yield model, batch
    torch.set_num_threads(old_threads)


def test_rmu_observes_only_layer_7_and_updates_down_proj_5_6_7(model_and_batch):
    model, batch = model_and_batch
    model = NativeLocalUpdate().prepare(model, {})
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    expected_names = {f"model.layers.{layer}.mlp.down_proj.weight" for layer in [5, 6, 7]}
    assert trainable == expected_names
    before = {name: value.detach().clone() for name, value in model.named_parameters()}
    reference = ReferenceModel.from_spec(model, {"model":{"reference":{"mode":"initial_model"}},"update":{"mode":"native_local"},"method":{"requires_reference":True}})
    requirements = LossRequirements(frozenset({"forget_hidden_states", "retain_hidden_states", "reference_retain_hidden_states", "control_vector"}), needs_reference=True)
    builder = CausalLMSignalBuilder(seed=7, steering_coeff=3.0)
    context = builder.build(model, reference, {"forget":batch,"retain":batch}, requirements, device=batch['input_ids'].device)
    expected = model(**batch, output_hidden_states=True).hidden_states[8]
    assert context["forget_hidden_states"].shape == (2, 6, 16)
    assert torch.allclose(context["forget_hidden_states"], expected)
    assert torch.allclose(context["reference_retain_hidden_states"], expected)
    assert context["control_vector"].shape == (16,)
    assert torch.allclose(context["control_vector"].norm(), torch.tensor(3.0), atol=1e-5)
    optimizer = torch.optim.SGD([parameter for parameter in model.parameters() if parameter.requires_grad], lr=.1)
    build_loss('rmu_steering').compute(LossContext(context)).value.backward()
    assert all(parameter.grad is not None and parameter.grad.abs().sum() > 0 for parameter in model.parameters() if parameter.requires_grad)
    optimizer.step()
    changed = {name for name,value in model.named_parameters() if not torch.equal(before[name],value)}
    assert changed == expected_names


def test_rmu_custom_layers_observe_last_selected_block(model_and_batch):
    model, batch = model_and_batch
    builder = CausalLMSignalBuilder(layers=[1, 3, 4])
    requirements = LossRequirements(frozenset({'forget_hidden_states'}))
    context = builder.build(model,None,{'forget':batch},requirements,device=batch['input_ids'].device)
    expected = model(**batch,output_hidden_states=True).hidden_states[5]
    assert torch.allclose(context['forget_hidden_states'],expected)
    model = NativeLocalUpdate().prepare(model,{'rmu':{'layers':[1,3,4]}})
    assert {name for name,p in model.named_parameters() if p.requires_grad} == {f'model.layers.{layer}.mlp.down_proj.weight' for layer in [1,3,4]}


def test_rmu_coefficient_scales_a_seeded_random_direction(model_and_batch):
    model, batch = model_and_batch
    requirements = LossRequirements(frozenset({'forget_hidden_states','control_vector'}))
    unit = CausalLMSignalBuilder(seed=42,steering_coeff=1.)
    scaled = CausalLMSignalBuilder(seed=42,steering_coeff=3.)
    first = unit.build(model,None,{'forget':batch},requirements,device=batch['input_ids'].device)['control_vector']
    second = scaled.build(model,None,{'forget':batch},requirements,device=batch['input_ids'].device)['control_vector']
    assert torch.allclose(first.norm(),torch.tensor(1.))
    assert torch.allclose(second,3*first)
    assert torch.allclose(second.norm(),torch.tensor(3.))


def test_rmu_random_control_is_reused(model_and_batch):
    model,batch = model_and_batch
    builder = CausalLMSignalBuilder()
    requirements = LossRequirements(frozenset({'forget_hidden_states','control_vector'}))
    first = builder.build(model,None,{'forget':batch},requirements,device=batch['input_ids'].device)['control_vector'].clone()
    builder.seed = 999  # Changing the RNG seed must not replace the cached control vector.
    second = builder.build(model,None,{'forget':batch},requirements,device=batch['input_ids'].device)['control_vector']
    assert torch.equal(first,second)


@pytest.mark.parametrize('layers',[[],[7,5,6],[5,5,7],[-1],[True],[1.5],'5,6,7'])
def test_rmu_rejects_invalid_layer_selection(layers):
    with pytest.raises(ValueError,match='RMU layers'):
        resolve_rmu_layers(layers=layers)


def test_rmu_default_does_not_silently_change_for_small_models():
    with pytest.raises(ValueError,match='outside the model layer range'):
        resolve_rmu_layers(layer_count=3)


def test_rmu_rejects_ambiguous_legacy_hidden_state_selection(model_and_batch):
    model,batch = model_and_batch
    builder = CausalLMSignalBuilder(hidden_state_layer=2)
    with pytest.raises(ValueError,match='hidden_state_layer'):
        builder.build(model,None,{'forget':batch},LossRequirements(frozenset({'forget_hidden_states'})),device=batch['input_ids'].device)
