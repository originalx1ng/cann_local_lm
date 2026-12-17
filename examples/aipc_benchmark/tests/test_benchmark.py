"""Contract tests; synthetic measurements are confined to pytest temporary folders."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import ROOT, DATASET_SHA, read_json, write_json
from prepare_cases import prepare
from summarize import derive, percentile, summarize
from verify_package import verify
from compare import compare
from progress import observe, publish
from inventory import collect


def record(n=50):
    return dict(id='case', scenario='coding',dataset='fixture', model='qwen3.5', status='ok',
                target_tokens=1024,input_tokens=1024,completion_tokens=n,finish_reason=0,
                context_id=1,fresh_context=True,reported_cached_tokens=None,
                dataset_sha256=DATASET_SHA,task_sha256='task',start_us=100000,end_us=2200000,
                tokens=[dict(id=i,timestamp_us=200000+i*40000,text='x',special=False) for i in range(n)])


def test_metrics_use_decode_window_not_e2e():
    result=derive(record())
    assert result['ttft_ms']==100
    assert result['e2e_ms']==2100
    assert result['tpot_ms']==40
    assert result['gen_tps']==25


def test_visible_ttft_excludes_special_tokens():
    row=record(); row['tokens'][0]['special']=True
    result=derive(row)
    assert result['ttft_token_ms']==100
    assert result['ttft_ms']==140


def test_unobserved_eos_does_not_inflate_speed():
    row=record(); row['tokens'].pop(); row['finish_reason']=1
    result=derive(row)
    assert result['gen_tps'] is None
    assert result['gen_tps_invalid']=='unobserved_stop_token'


def test_short_output_retains_ttft():
    result=derive(record(4))
    assert result['ttft_ms']==100
    assert result['gen_tps_invalid']=='completion_too_short'


@pytest.mark.parametrize('mutation',[{'input_tokens':1023},{'fresh_context':False},{'reported_cached_tokens':1}])
def test_contract_violation_rejected(mutation):
    row=record(); row.update(mutation)
    with pytest.raises(ValueError): derive(row)


def test_invalid_timestamp_rejected():
    row=record(); row['tokens'][0]['timestamp_us']=0
    with pytest.raises(ValueError): derive(row)


def test_memory_window_and_absent_counters():
    samples=[dict(timestamp_us=50000,system_used_gib=100),
             dict(timestamp_us=110000,system_used_gib=5),
             dict(timestamp_us=300000,system_used_gib=6)]
    result=derive(record(),samples,4)
    assert result['peak_used_gib']==6
    assert result['memory_peak_increase_gib']==2
    assert result['physical_read_bytes'] is None
    assert result['memory_max_gap_ms']==190


def write_fixture(tmp_path,rows):
    cases=dict(model={'id':'qwen3.5','label':'SYNTHETIC TEST'},scope='smoke',dataset_sha256=DATASET_SHA,max_tokens=50,temperature=0,
               cases=[dict(id='case',scenario='coding',task_sha256='task'),dict(id='missing',scenario='coding',task_sha256='task')],
               measurement_boundary='synthetic test fixture')
    write_json(tmp_path/'cases.json',cases)
    (tmp_path/'records.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows),encoding='utf-8')


def test_partial_report_keeps_missing_and_warnings(tmp_path):
    write_fixture(tmp_path,[record()])
    result=summarize(tmp_path)
    assert result['status']=='incomplete'
    assert result['tables'][0]['missing']==1
    assert result['baseline_used_gib'] is None
    assert (tmp_path/'report.html').is_file()


def test_duplicate_ids_and_fingerprint_rejected(tmp_path):
    write_fixture(tmp_path,[record(),record()])
    with pytest.raises(ValueError): summarize(tmp_path)
    row=record(); row['task_sha256']='wrong'
    write_fixture(tmp_path,[row])
    with pytest.raises(ValueError): summarize(tmp_path)


def test_percentile_definition():
    assert percentile([1,2,3,4],.5)==2.5
    assert percentile([1,2,3,4],.95)==pytest.approx(3.85)
    assert percentile([None],.5) is None


def test_relocated_assets():
    assert verify()['text_cases']==240


def test_template_preserves_tasks(tmp_path):
    # Tiny explicit template fixture; no real HF assets needed for unit tests.
    hf=tmp_path/'hf'; hf.mkdir()
    write_json(hf/'tokenizer_config.json',{})
    (hf/'tokenizer.json').write_text('{}',encoding='utf-8')
    (hf/'chat_template.jinja').write_text('{% for m in messages %}<{{m.role}}>{{m.content}}</{{m.role}}>{% endfor %}<assistant>',encoding='utf-8')
    result=prepare('qwen3.5',tmp_path/'cases.json',hf,1)
    assert len(result['cases'])==8
    assert all(row['suffix'].endswith('</user><assistant>') for row in result['cases'])
    assert all(row['body'] and row['task_sha256'] for row in result['cases'])


def test_comparison_rejects_different_samples(tmp_path):
    a=tmp_path/'a'; b=tmp_path/'b'; a.mkdir(); b.mkdir()
    write_fixture(a,[record()]); write_fixture(b,[record()])
    rows=compare([a,b],tmp_path/'comparison')
    assert len(rows)==2 and rows[0]['missing']==1
    cases=read_json(b/'cases.json'); cases['cases'].pop()
    write_json(b/'cases.json',cases)
    with pytest.raises(ValueError,match='Different samples'):
        compare([a,b],tmp_path/'wrong-comparison')


def test_full_report_rejects_wrong_sample_counts(tmp_path):
    write_fixture(tmp_path,[record()])
    cases=read_json(tmp_path/'cases.json'); cases['scope']='full_1k'
    write_json(tmp_path/'cases.json',cases)
    with pytest.raises(ValueError,match='exactly 10'):
        summarize(tmp_path)


def test_live_progress_uses_complete_records_and_escapes_html(tmp_path):
    write_fixture(tmp_path,[record()])
    write_json(tmp_path/'capture.json',dict(remote='/fixture',exit_code=None))
    class Device:
        def shell(self,command):
            return 'COUNT 1\n'+json.dumps(record())+'\n'
    result=observe(tmp_path,Device())
    assert result['recorded']==1 and result['current_id']=='missing'
    assert result['last_e2e_s']==2.1
    publish(tmp_path,[result],'Testing <synthetic>')
    assert '&lt;synthetic&gt;' in (tmp_path/'progress.html').read_text(encoding='utf-8')
    assert read_json(tmp_path/'progress.json')['runs'][0]['recorded']==1


def test_weight_inventory_deduplicates_manifest_references():
    class Device:
        def shell(self,command):
            if command.endswith('/model.json'):
                return json.dumps(dict(embedding_config=dict(embedding_weights='/model/embedding')))
            if '/meta.json' in command:
                return json.dumps(dict(hash_to_weight_file={'a':'weight/current','b':'weight/current'}))
            if command.startswith('stat'): return '100\n'
            raise AssertionError(command)
    result=collect(Device(),'/model','model.json')
    assert len(result['files'])==3 and result['total_bytes']==300
    assert result['weight_resident_gib'] is None


def test_failed_suite_still_publishes_comparison(tmp_path,monkeypatch):
    import suite
    from types import SimpleNamespace
    smoke=tmp_path/'smoke'; smoke.mkdir()
    failed=record(); failed['status']='failed'; failed['error']='synthetic backend failure'
    write_fixture(smoke,[failed])
    write_json(smoke/'capture.json',dict(remote='/fixture',exit_code=1))
    summarize(smoke)
    class Device:
        TARGET='fixture'
        def shell(self,command): return 'EXIT 1\nCOUNT 1\n'+json.dumps(failed)+'\n'
    monkeypatch.setattr(suite,'select_device',lambda *args: Device())
    out=tmp_path/'suite'
    args=SimpleNamespace(out=out,resume_monitor=False,smoke_only=True,resume_smoke=smoke,
                         hdc='fixture',target='fixture',timeout=1,reuse_build=tmp_path)
    with pytest.raises(RuntimeError,match='Initial smoke failed'): suite.run(args)
    results=read_json(out/'comparison/comparison.json')
    assert results[0]['failed']==1 and results[0]['missing']==1
    assert results[0]['ttft_ms_p50'] is None
    assert read_json(out/'suite.json')['status']=='failed'
