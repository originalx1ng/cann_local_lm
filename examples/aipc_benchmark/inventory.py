"""Inventory only weight files referenced by the deployed model manifests."""
import hashlib
import json
from pathlib import PurePosixPath
import shlex


def collect(device, root, meta_name):
    manifests={}; paths=set()
    meta=json.loads(device.shell('cat '+shlex.quote(root+'/'+meta_name)))
    for stage in ('prefill','decode'):
        directory=root+'/'+stage+'/weight'
        source=device.shell('cat '+shlex.quote(directory+'/meta.json'))
        manifest=json.loads(source)
        manifests[stage]=hashlib.sha256(source.replace('\r','').encode()).hexdigest()
        # Match the engine's graph-relative manifest handling. Ignore stale files
        # in the deployed weight directory that are not referenced by this graph.
        paths.update(directory+'/'+PurePosixPath(p).name for p in manifest['hash_to_weight_file'].values())
    embedding=meta.get('embedding_config',{}).get('embedding_weights')
    if embedding:
        paths.add(embedding.replace('/storage/Users/currentUser/','/storage/media/100/local/files/Docs/',1))
    files=[]
    for path in sorted(paths):
        size=device.shell('stat -c %s '+shlex.quote(path)).strip()
        if not size.isdigit(): raise ValueError('Cannot stat referenced weight: '+path)
        files.append(dict(path=path,bytes=int(size)))
    total=sum(row['bytes'] for row in files)
    return dict(schema='cann-aipc-weights/v1',files=files,total_bytes=total,total_gib=total/2**30,
                manifests_sha256=manifests,weight_resident_gib=None,
                scope='Referenced deployed files: prefill + decode + host embedding; unique paths, logical file bytes. Not NPU resident bytes.',
                embedding_type=meta.get('embedding_config',{}).get('embedding_type'),
                kv_cache_type=meta.get('model_config',{}).get('kv_cache_type'),
                compiled_weight_precision=None)
