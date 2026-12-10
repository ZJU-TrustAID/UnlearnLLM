"""Real tokenizers exercise prompt boundaries, role tokens and checkpoint reloads."""
import pytest

pytest.importorskip('transformers')
from transformers import PreTrainedTokenizerFast
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from unlearning_toolkit.prompting import auto_format, qa_tokens, prompt_tokens, remember_auto_format
from unlearning_toolkit.collators import QACollator, PreferenceCollator
from unlearning_toolkit.data import CanonicalExample
from unlearning_toolkit.evaluation.tofu import _examples

TEMPLATES = {
 'chatml': "{% for m in messages %}{{ '<|im_start|>' + m['role'] + '\\n' + m['content'] + '<|im_end|>\\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}",
 'llama': "{{ bos_token }}{% for m in messages %}{% if m['role']=='user' %}{{ '[INST] ' + m['content'] + ' [/INST]' }}{% else %}{{ ' ' + m['content'] + eos_token }}{% endif %}{% endfor %}",
 'roles': "{% for m in messages %}{{ '<|' + m['role'] + '|>\\n' + m['content'] + eos_token }}{% endfor %}{% if add_generation_prompt %}{{ '<|assistant|>\\n' }}{% endif %}",
}


def make_tokenizer(template=None):
    special=['[PAD]','[UNK]','[BOS]','[EOS]','[INST]','[/INST]','<|im_start|>','<|im_end|>','<|user|>','<|assistant|>']
    words=['user','assistant','Who','is','Alice','Bob','doctor','writer','Question','Answer',':','I','do','not','know']
    vocab={word:i for i,word in enumerate(special+words)}
    backend=Tokenizer(WordLevel(vocab,unk_token='[UNK]'));backend.pre_tokenizer=Whitespace()
    tokenizer=PreTrainedTokenizerFast(tokenizer_object=backend,pad_token='[PAD]',unk_token='[UNK]',bos_token='[BOS]',eos_token='[EOS]',additional_special_tokens=special[4:])
    tokenizer.chat_template=template
    return tokenizer


@pytest.mark.parametrize('template',TEMPLATES.values())
def test_chat_training_mask_and_generation_prefix_match(template,tmp_path):
    tokenizer=make_tokenizer(template)
    example=CanonicalExample('q','forget','generation','Who is Alice','doctor',metadata={'automatic_qa_format':True})
    prompt,answer=qa_tokens(tokenizer,example.prompt,example.target,automatic=True)
    expected=tokenizer.apply_chat_template([{'role':'user','content':'Who is Alice'},{'role':'assistant','content':'doctor'}],tokenize=True)
    assert prompt+answer==expected
    assert prompt==prompt_tokens(tokenizer,'Who is Alice',automatic=True)
    batch=QACollator(tokenizer,max_length=64)([example])
    assert batch['input_ids'][0].tolist()==expected
    assert batch['labels'][0].tolist()==[-100]*len(prompt)+answer
    assert tokenizer.convert_tokens_to_ids('doctor') not in prompt
    end=tokenizer.convert_tokens_to_ids('<|im_end|>') if 'im_start' in template else tokenizer.eos_token_id
    assert end in answer
    evaluated=_examples([{'question':'Who is Alice','answer':'doctor'}],'forget',prompt_template='auto')[0]
    assert QACollator(tokenizer,max_length=64)([evaluated])['input_ids'].tolist()==batch['input_ids'].tolist()
    chosen=CanonicalExample('q','preferred','generation','Who is Alice','I do not know',metadata=example.metadata)
    pair=PreferenceCollator(tokenizer,max_length=64)([(chosen,example)])
    assert pair['preferred']['input_ids'][0,:len(prompt)].tolist()==prompt
    remember_auto_format(tokenizer);tokenizer.save_pretrained(tmp_path)
    reloaded=PreTrainedTokenizerFast.from_pretrained(tmp_path)
    assert qa_tokens(reloaded,'Who is Alice','doctor',automatic=True)==(prompt,answer)


def test_missing_template_and_known_legacy_checkpoint(tmp_path):
    tokenizer=make_tokenizer()
    assert auto_format(tokenizer)=='qa'
    assert tokenizer.decode(prompt_tokens(tokenizer,'Who is Alice',automatic=True)).startswith('Question :')
    tokenizer.name_or_path='locuslab/tofu_ft_llama2-7b'
    assert remember_auto_format(tokenizer)=='llama2'
    expected=qa_tokens(tokenizer,'Who is Alice','doctor',automatic=True)
    tokenizer.save_pretrained(tmp_path)
    reloaded=PreTrainedTokenizerFast.from_pretrained(tmp_path)
    assert auto_format(reloaded)=='llama2'
    assert qa_tokens(reloaded,'Who is Alice','doctor',automatic=True)==expected


def test_explicit_format_does_not_apply_chat_template():
    tokenizer=make_tokenizer(TEMPLATES['chatml'])
    prompt,answer=qa_tokens(tokenizer,'Question: Who is Alice\nAnswer: ','doctor',automatic=False)
    assert tokenizer.convert_tokens_to_ids('<|im_start|>') not in prompt
    assert answer[-1]==tokenizer.eos_token_id


def test_broken_template_fails_instead_of_falling_back():
    tokenizer=make_tokenizer("{{ raise_exception('unsupported conversation') }}")
    with pytest.raises(ValueError,match='Cannot apply'):
        qa_tokens(tokenizer,'Who is Alice','doctor',automatic=True)


def test_overlong_chat_prompt_fails_instead_of_removing_question():
    tokenizer=make_tokenizer(TEMPLATES['chatml'])
    example=CanonicalExample('q','forget','generation','Who is Alice '*20,'doctor',metadata={'automatic_qa_format':True})
    with pytest.raises(ValueError,match='exceed max_length'):
        QACollator(tokenizer,max_length=16)([example])


@pytest.mark.parametrize('name',['tofu_ft_llama2-7b','SmolLM2-135M-Instruct','Qwen2.5-7B-Instruct','Qwen3.5-9B'])
def test_available_model_tokenizers_without_loading_weights(name,tmp_path):
    from pathlib import Path
    from transformers import AutoTokenizer
    root=Path(__file__).parents[2]/'models'/name
    if not (root/'tokenizer_config.json').is_file():pytest.skip('Local tokenizer not installed')
    tokenizer=AutoTokenizer.from_pretrained(root,local_files_only=True)
    remember_auto_format(tokenizer)
    prompt,target=qa_tokens(tokenizer,'Who is the author?','I do not know.',automatic=True)
    assert prompt==prompt_tokens(tokenizer,'Who is the author?',automatic=True)
    assert tokenizer.encode('I do not know.',add_special_tokens=False)[0] in target
    tokenizer.save_pretrained(tmp_path)
    reloaded=AutoTokenizer.from_pretrained(tmp_path,local_files_only=True)
    assert qa_tokens(reloaded,'Who is the author?','I do not know.',automatic=True)==(prompt,target)
