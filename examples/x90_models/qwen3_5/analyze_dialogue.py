"""Validate the 16-request dialogue experiment and combine its trace/memory axes."""
import argparse
import csv
import hashlib
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(root, allow_failed_requests=False):
    capture = json.loads((root/'capture.json').read_text(encoding='utf-8'))
    assert capture['suite'] == 'dialogue'
    if not allow_failed_requests: assert capture['exit_code'] == 0
    metrics = read_csv(root/'memory-metrics.csv')
    events = read_csv(root/'memory-events.csv')
    allocations = read_csv(root/'memory-memory.csv')
    tokens = read_csv(root/'memory-tokens.csv')
    backend_returns = [e for e in events if e['name']=='backend.return_status']
    backend_failures = [e for e in backend_returns if int(e['count'])!=0]
    composition = json.loads((root/'memory-composition-summary.json').read_text(encoding='utf-8'))
    memory_summary = json.loads((root/'memory-summary.json').read_text(encoding='utf-8'))
    sampler = json.loads((root/'sampler-stats.json').read_text(encoding='utf-8'))
    samples = read_csv(root/'memory-composition-250ms.csv')
    clocks = read_csv(root/'memory-clock.csv')
    origin = int(clocks[0]['monotonic_us'])
    offset = composition['clock_offset_us']
    assert 0 < len(metrics) <= 16
    if not allow_failed_requests: assert len(metrics)==16 and all(int(r['status'])==0 for r in metrics)
    assert not any(e['name'] == 'trace.dropped' for e in events)
    assert not memory_summary['live_at_exit'] and memory_summary['untracked_frees'] == 0
    assert memory_summary['allocation_events'] == memory_summary['matched_frees']
    expected = []
    for kind in ('short', 'long'):
        expected += [(kind+'_single', repeat) for repeat in range(2)]
        expected += [(kind+'_dialogue_r'+str(turn), repeat) for repeat in range(2) for turn in range(1, 4)]
    assert [(r['case'], int(r['repeat'])) for r in metrics] == expected[:len(metrics)]
    token_map = defaultdict(list)
    for token in tokens:
        token_map[token['case'], token['repeat']].append(token)
    report = []
    prior = None
    for request in metrics:
        case, repeat, context = request['case'], int(request['repeat']), int(request['context'])
        start, end = int(request['start_us']), int(request['end_us'])
        own = [e for e in events if int(e['context']) == context and start <= int(e['start_us']) <= end]
        cache_events = [e for e in own if e['name'].startswith('cache.')]
        cache = {e['name'][6:]: int(e['count']) for e in cache_events}
        assert len(cache_events) == len(cache) == 7, (case, repeat, cache)
        assert cache['input_tokens'] == cache['reused_tokens'] + cache['prefill_tokens']
        prefill = [e for e in own if e['name']=='scheduler.step' and e['phase']=='prefill']
        decode = [e for e in own if e['name']=='scheduler.step' and e['phase']=='decode']
        sampling = [e for e in own if e['name']=='sample.total']
        backend = [e for e in own if e['name']=='backend.run_sync']
        if int(request['status'])==0:
            assert sum(int(e['count']) for e in prefill) == cache['prefill_tokens']
            assert len(prefill) == (cache['prefill_tokens']+63)//64
            assert len(decode) == int(request['total_tokens'])-1
            assert len(sampling) == int(request['total_tokens'])
        else:
            assert len(prefill) <= (cache['prefill_tokens']+63)//64
            assert int(request['total_tokens']) <= len(sampling)
        assert len(backend) == len(prefill)+len(decode)
        kv_alloc = sum(int(e['bytes']) for e in allocations if e['action']=='alloc'
                       and e['category']=='kv.buffer' and int(e['context'])==context
                       and int(request['prepare_start_us']) <= int(e['time_us']) <= end)
        if case.endswith('_r2'):
            assert prior and prior['case']==case[:-1]+'1' and int(prior['context'])==context
            assert cache['hit']==0 and cache['reused_tokens']==0 and cache['history_tokens']==0
            assert int(request['create_us'])==0 and int(request['set_us'])==0 and kv_alloc==0
            expected_cache = 'reuse_context_full_prefill_cache_disabled'
        else:
            assert cache['hit']==0 and cache['reused_tokens']==0 and cache['history_tokens']==0
            assert context != int(request['previous_context']) and kv_alloc>0
            expected_cache = 'compressed_summary_fresh_context' if case.endswith('_r3') else 'fresh_context'
        stem = 'memory-'+case+'-'+str(repeat)
        prompt = (root/(stem+'-prompt.txt')).read_bytes()
        ids = (root/(stem+'-ids.txt')).read_text().split()
        assert len(ids)==int(request['total_tokens'])
        callbacks = token_map[case, str(repeat)]
        assert len(callbacks)==int(request['visible_tokens'])
        if callbacks: assert int(callbacks[0]['timestamp_us'])-start==int(request['ttft_us'])
        pss = [r for r in samples if r['pss_valid']=='1'
               and start <= float(r['device_uptime_s'])*1e6-offset <= end]
        row = dict(request_id=int(request['request_id']), case=case, repeat=repeat, context=context,
                   policy=expected_cache, status=int(request["status"]), **cache, output_tokens=int(request['total_tokens']),
                   finish_reason=int(request['finish_reason']), prefill_chunks=len(prefill), decode_steps=len(decode),
                   ttft_ms=int(request['ttft_us'])/1000, request_ms=int(request['request_us'])/1000,
                   context_prepare_ms=(start-int(request['prepare_start_us']))/1000,
                   prefill_ms=sum(int(e['duration_us']) for e in prefill)/1000,
                   decode_ms=sum(int(e['duration_us']) for e in decode)/1000,
                   backend_ms=sum(int(e['duration_us']) for e in backend)/1000,
                   sampling_ms=sum(int(e['duration_us']) for e in sampling)/1000,
                   new_kv_payload_bytes=kv_alloc,
                   linear_state_reset_count=sum(e["name"]=="linear_state.reset_lane" for e in own),
                   pss_mean_bytes=statistics.mean(int(r['pss_total_bytes']) for r in pss) if pss else None,
                   pss_peak_bytes=max(int(r['pss_total_bytes']) for r in pss) if pss else None,
                   prompt_sha256=hashlib.sha256(prompt).hexdigest())
        report.append(row)
        prior = request
    if len(metrics)==16: assert len({int(r['context']) for r in metrics}) == 12
    comparisons = {}
    for case in dict.fromkeys(r['case'] for r in metrics):
        group = [r for r in report if r['case']==case]
        if len(group)!=2:
            comparisons[case] = dict(repeats_available=len(group))
            continue
        a, b = group
        ids_a = (root/f'memory-{case}-0-ids.txt').read_text().split()
        ids_b = (root/f'memory-{case}-1-ids.txt').read_text().split()
        comparisons[case] = dict(prompt_equal=a['prompt_sha256']==b['prompt_sha256'], ids_equal=ids_a==ids_b)
    # Retain output disagreements as evidence; they are not profiling failures.
    for kind in ('short', 'long'):
        ref_path = root/f'memory-{kind}_single-0-ids.txt'
        if not ref_path.exists(): continue
        reference = ref_path.read_text().split()
        for repeat in range(2):
            if not (root/f'memory-{kind}_dialogue_r1-{repeat}-ids.txt').exists(): continue
            comparisons[f'{kind}_single_vs_dialogue_r1_{repeat}'] = dict(ids_equal=(root/f'memory-{kind}_dialogue_r1-{repeat}-ids.txt').read_text().split()==reference)
    for sample in samples:
        assert sum(int(sample[k]) for k in ('weight_candidate_bytes','kv_candidate_bytes',
                   'linear_conv_candidate_bytes','linear_recurrent_candidate_bytes','prefill_fm_bytes','decode_fm_bytes','unattributed_bytes'))==int(sample['new_hiaiserver_dma_bytes'])
        if sample['pss_valid']=='1':
            assert sum(int(sample[k]) for k in ('pss_anon_bytes','pss_file_bytes','pss_shmem_bytes','pss_residual_bytes'))==int(sample['pss_total_bytes'])
    write_csv(root/'request-analysis.csv', report)
    write_csv(root/'cache-decisions.csv', [{k:r[k] for k in ('request_id','case','repeat','context','policy',
              'input_tokens','history_tokens','lcp_tokens','reused_tokens','prefill_tokens','hit','wrapped','prefill_chunks','new_kv_payload_bytes')} for r in report])

    # Retain exact allocation-event peaks separately from periodic DMA snapshots.
    live, current, windows, window = {}, 0, [], None
    normal = max(memory_summary['kv_allocated_bytes_by_context'].values())
    peak_start = None
    for event in allocations:
        previous = current
        if event['action']=='alloc' and event['category']=='kv.buffer':
            live[event['object']] = int(event['bytes'])
            current += int(event['bytes'])
        elif event['action']=='free' and event['object'] in live:
            current -= live.pop(event['object'])
        else:
            continue
        stamp = int(event['time_us'])
        if previous <= normal < current:
            window = dict(context=int(event['context']), start_s=(stamp-origin)/1e6, peak_bytes=current)
        if window:
            window['peak_bytes'] = max(window['peak_bytes'], current)
        if current==2*normal and previous<current:
            peak_start = stamp
        if previous==2*normal and current<previous:
            window['full_peak_ms'] = (stamp-peak_start)/1000
        if previous>normal>=current:
            window['end_s'] = (stamp-origin)/1e6
            window['overlap_ms'] = (window['end_s']-window['start_s'])*1000
            windows.append(window)
            window = None
    assert current==0 and window is None
    if windows:
        write_csv(root/'kv-overlap-audit.csv', windows)

    trace = json.loads((root/'memory-with-memory.json').read_text(encoding='utf-8'))
    trace_origin = trace['otherData']['origin_us']
    # The combined view shows requested PSS metrics rather than proc/status RSS.
    trace['traceEvents'] = [e for e in trace['traceEvents'] if not (
        e.get('pid')==3 and (e.get('name','').startswith('process.') or
                            e.get('args',{}).get('category','').startswith('process.')))]
    for event in trace['traceEvents']:
        if event['ph']=='M' and event['name']=='process_name' and event.get('pid')==3:
            event['args']['name'] = 'Allocation ledger | payload/mapping sizes, not resident PSS'
    output = trace['traceEvents']
    sampling_label = f"target 250 ms, actual mean {composition['interval_s']['mean']*1000:.2f} ms"
    for pid, name in [(4,'DMA-BUF | '+sampling_label+' | inferred ownership; not additive with PSS'),
                      (5,'Process PSS | '+sampling_label+' | file / anonymous / shmem'),
                      (6,'Cache decisions | token counts, context lifecycle')]:
        output.append(dict(ph='M', name='process_name', pid=pid, args=dict(name=name)))
    for sample in samples:
        dma_stamp = origin + int(round(float(sample['dma_elapsed_s'])*1e6)) - trace_origin
        pss_stamp = int(round(float(sample['device_uptime_s'])*1e6-offset-trace_origin))
        # Include the startup hold before the first engine span. The final trace
        # origin is process.start, whereas trace_origin is the first host span.
        if dma_stamp + trace_origin >= origin:
            output.append(dict(ph='C',pid=4,tid=1,name='DMA-BUF composition (MiB)',ts=dma_stamp,
                               args={k.replace('_bytes','_MiB'):int(sample[k])/2**20 for k in ('weight_candidate_bytes','kv_candidate_bytes','linear_conv_candidate_bytes','linear_recurrent_candidate_bytes','prefill_fm_bytes','decode_fm_bytes','unattributed_bytes')}))
        if sample['pss_valid']=='1' and pss_stamp + trace_origin >= origin:
            output.append(dict(ph='C',pid=5,tid=1,name='PSS composition (MiB)',ts=pss_stamp,
                               args={k.replace('_bytes','_MiB'):int(sample[k])/2**20 for k in ('pss_anon_bytes','pss_file_bytes','pss_shmem_bytes','pss_residual_bytes')}))
    for request, row in zip(metrics, report):
        output.append(dict(ph='I',s='t',pid=6,tid=1,name=f"{row['case']} repeat={row['repeat']} cache={'HIT' if row['hit'] else 'MISS'}",
                           ts=int(request['start_us'])-trace_origin,args=row))
        output.append(dict(ph='C',pid=6,tid=2,name='Request token counts',ts=int(request['start_us'])-trace_origin,
                           args={k:row[k] for k in ('input_tokens','reused_tokens','prefill_tokens')}))
        if row['case'].endswith('_r3'):
            output.append(dict(ph='X',pid=6,tid=3,name='Summary applied + Context rebuilt (summary prepared offline)',
                               ts=int(request['prepare_start_us'])-trace_origin,
                               dur=int(request['start_us'])-int(request['prepare_start_us']),
                               args=dict(old_context=int(request['previous_context']),new_context=row['context'],policy=row['policy'])))
    for event in backend_failures:
        output.append(dict(ph='I',s='t',pid=6,tid=4,name='Backend failure status='+event['count'],
                           ts=int(event['start_us'])-trace_origin,
                           args=dict(context=int(event['context']),step=int(event['step']),phase=event['phase'],status=int(event['count']))))
    for event in output:
        if 'ts' in event:
            event['ts'] += trace_origin-origin
    for event in clocks:
        output.append(dict(ph='I',s='g',pid=6,tid=3,name=event['event'],ts=int(event['monotonic_us'])-origin))
    boundaries = {e['event']:int(e['monotonic_us']) for e in clocks}
    for stage, label in [('load','Model load (ExecutorCreate)'), ('unload','Model unload (Context + Executor destroy)')]:
        begin, end = boundaries.get(f'model.{stage}.begin'), boundaries.get(f'model.{stage}.end')
        if begin is not None and end is not None:
            output.append(dict(ph='X',pid=6,tid=5,name=label,ts=begin-origin,dur=end-begin))
    output.sort(key=lambda e:(0 if e['ph']=='M' else 1,e.get('ts',0),-e.get('dur',0)))
    trace['otherData'].update(origin_us=origin,suite='dialogue',requests=len(metrics),expected_requests=16,
        engine_git_head=capture.get('engine_git_head'),binary_sha256=capture['binary_sha256'],
        compression_policy=capture['compression_policy'], model=capture['model'],prefix_cache_enabled=capture['prefix_cache_enabled'],
        memory_sampling=dict(target_interval_s=composition['target_interval_s'],
            actual_interval_s=composition['interval_s'],
            sampling_rate_within_5_percent=composition.get('sampling_rate_within_5_percent',True),
            skipped_deadlines=sampler['skipped_deadlines'],
            irregular_sampling_explicitly_allowed=composition.get('irregular_sampling_explicitly_allowed', False)),
        scope='Entire benchmark process: measured host spans, cache decisions, allocation ledger, periodic DMA/PSS. No kernel scheduler or NPU-internal operator trace.',
        pss_note='PSS and DMA-BUF/ledger sizes are distinct accounting domains. Periodic reads are non-atomic.')
    (root/'global-trace.json').write_text(json.dumps(trace,ensure_ascii=False,separators=(',',':')),encoding='utf-8')
    validation = dict(requests=len(metrics),expected_requests=16,successful_requests=sum(int(r['status'])==0 for r in metrics),failed_requests=[dict(case=r['case'],repeat=r['repeat'],status=r['status'],total_tokens=r['total_tokens']) for r in metrics if int(r['status'])!=0],contexts=len({int(r['context']) for r in metrics}),same_context_requests=sum(r['case'].endswith('_r2') for r in metrics),cache_hit_requests=sum(r['hit'] for r in report),compressed_miss_requests=sum(r['case'].endswith('_r3') for r in metrics),
                      expected_cache_states_verified=True,same_context_requests_allocate_no_new_kv=True,
                      prompt_and_output_comparisons=comparisons,
                      allocation_events=memory_summary['allocation_events'],matched_frees=memory_summary['matched_frees'],
                      sample_stack_sums_valid=True,sampler=sampler,sampling_interval_s=composition['interval_s'],
                      kv_count_outside_read_window=composition['kv_count_outside_read_window'],
                      kv_midpoint_count_mismatches=composition['kv_count_mismatches'],
                      global_trace_events=len(output),kv_overlap_windows=len(windows))
    validation.update(backend_status_recorded=bool(backend_returns),backend_failure_events=backend_failures)
    validation['sampling_rate_within_5_percent'] = composition.get('sampling_rate_within_5_percent',True)
    (root/'validation.json').write_text(json.dumps(validation,indent=2),encoding='utf-8')
    grouped = []
    for case in dict.fromkeys(r['case'] for r in report):
        subset = [r for r in report if r['case']==case and r['status']==0]
        if not subset: continue
        grouped.append(dict(case=case,**{key:statistics.mean(r[key] for r in subset) for key in (
            'input_tokens','reused_tokens','prefill_tokens','prefill_chunks','ttft_ms','request_ms','context_prepare_ms','prefill_ms','decode_ms','backend_ms','sampling_ms')}))
    write_csv(root/'comparison-means.csv',grouped)
    print(json.dumps(validation,indent=2))
    print('MEANS',json.dumps(grouped))
    return report,validation


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results',type=Path)
    parser.add_argument('--allow-failed-requests',action='store_true')
    args=parser.parse_args()
    analyze(args.results,args.allow_failed_requests)
