"""Accounting tests: missing data, proportional shares and overlapping wall spans."""
import csv
import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import write_json
from pss_components import pss_rows, samples, PSS
from timing_breakdown import analyze, union, subtract, intersection, duration


def test_pss_mapping_partition_does_not_add_rollup_or_dma_size(tmp_path):
    write_json(tmp_path/'weights.json',{'files':[{'path':'/model/embedding_weights'}]})
    text = '''@@SAMPLE\t0\t10.00\t42
@@PROCESS\t42\trunner\t10.00
@@SMAPS
1000-2000 r--p 00000000 00:01 5 /model/embedding_weights
Size: 4096 kB
Rss: 4096 kB
Pss: 100 kB
2000-3000 rw-p 00000000 00:00 0 [anon:native_heap:main]
Size: 1000 kB
Pss: 200 kB
3000-4000 rw-s 00000000 00:00 0 anon_inode:dmabuf
Size: 9000000 kB
Pss: 0 kB
@@ROLLUP
Pss: 305 kB
@@PROCESS_END\t10.10
@@PROCESS\t8\tservice\t10.10
@@SMAPS
1000-2000 r--p 00000000 00:01 5 /model/embedding_weights
Size: 4096 kB
Pss: 50 kB
@@ROLLUP
Pss: 50 kB
@@PROCESS_END\t10.20
@@END\t10.20
'''
    (tmp_path/'pss-samples.raw').write_text(text)
    rows,audit = pss_rows(tmp_path,0,10_000_000)
    row = rows[0]
    assert row['total_bytes']==350*1024
    assert row['weights_bytes']==150*1024
    assert row['independent_rollup_bytes']==355*1024
    assert row['dmabuf_pss_bytes']==0
    assert sum(row[k+'_bytes'] for k,_,_ in PSS)==row['total_bytes']
    assert audit[0]['rollup_minus_mapping_bytes']==5*1024
    (tmp_path/'pss-samples.raw').write_text(text.replace('Pss: 200 kB','Permission denied'))
    rows,_ = pss_rows(tmp_path,0,0)
    assert not rows[0]['valid'] and rows[0]['total_bytes'] is None
    (tmp_path/'pss-samples.raw').write_text(text.rsplit('@@END',1)[0])
    with pytest.raises(ValueError,match='Truncated'):
        list(samples(tmp_path/'pss-samples.raw'))


def test_interval_partition_handles_nesting_and_boundary_clipping():
    assert union([(1,5),(3,8),(8,10)])==[(1,10)]
    assert subtract([(0,20)],[(2,8),(6,12),(16,25)])==[(0,2),(12,16)]
    assert intersection([(0,10)],[(8,30)])==[(8,10)]


def test_failure_timing_clips_inflight_events_and_excludes_warmup(tmp_path):
    write_json(tmp_path/'lifecycle.json',dict(model_load_begin_us=0,model_load_end_us=100,
        warmup_begin_us=110,warmup_end_us=200,model_unload_begin_us=900,model_unload_end_us=1000))
    record=dict(id='fixture',status='failed',prepare_start_us=210,start_us=300,end_us=800,
                cleanup_end_us=850,context_id=2)
    import json
    (tmp_path/'records.jsonl').write_text(json.dumps(record)+'\n')
    with (tmp_path/'engine-events.csv').open('w',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['name','phase','context','step','start_us','duration_us'])
        writer.writerows([
            ['scheduler.step','decode',1,1,120,50],
            ['request.submit','submit',2,0,300,50],
            ['scheduler.step','prefill',2,0,340,200],
            ['forward','prefill',2,0,350,170],
            ['postprocess','prefill_sample',2,0,530,30],
            ['scheduler.step','decode',2,1,600,300],
            ['backend.run_sync','decode',2,1,610,280],
        ])
    result=analyze(tmp_path)
    stages={s['key']:s['duration_us'] for s in result['stages']}
    assert stages['decode']==200
    assert stages['prefill']==190
    assert stages['post']==20
    assert stages['request_other']==40
    assert sum(stages.values())==1000
    assert result['request_duration_ms']==.5
    detail=next(r for r in result['rows'] if r['phase']=='decode' and r['event']=='backend.run_sync')
    assert detail['duration_ms']==.19
