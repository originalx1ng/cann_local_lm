"""Build a separately labelled diagnostic runner with raw NNRuntime return logging."""
import argparse
from pathlib import Path
import shutil
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import ROOT,REPO,read_json,write_json,sha256
from build import command,reuse_build


def instrument(out,tools=None):
    out=Path(out).resolve()
    info=read_json(out/'build.json'); tools=tools or info['tools']; sdk=Path(tools['sdk_native'])
    for name,digest in info['binaries'].items():
        if sha256(out/name)!=digest: raise ValueError('Original signed binary hash mismatch')
    engine=REPO/'cann_local_lm/engine'
    probe=Path(__file__).with_name('ndk_return_probe.cpp')
    args=[sdk/'llvm/bin/clang++.exe','--target=aarch64-linux-ohos',f'--sysroot={sdk}/sysroot',
          '-std=c++17','-O2','-Wall','-Wextra','-Werror','-fPIE','-pie','-pthread','-Wl,--export-dynamic',
          '-include',engine/'hiai_acl/src/ohos_compat.h']
    args += [f'-I{p}' for p in (engine,engine/'hiai_ndk/include',engine/'backend/api',engine/'external_cann',
                               REPO/'executorch_npu/third_party/nlohmann_json/include')]
    args += [ROOT/'benchmark_text.cpp',probe,f'-L{out}','-lcann_lm_engine','-o',out/'benchmark-text.unsigned']
    compile_s=command(args,out/'probe-build.log')
    sign_s=command([tools['java'],'-jar',tools['signer_jar'],'sign','-inFile',out/'benchmark-text.unsigned',
             '-outFile',out/'benchmark-text','-selfSign','1'],out/'sign-probe.log')
    info['binaries']['benchmark-text']=sha256(out/'benchmark-text')
    info['diagnostic_probe_sha256']=sha256(probe)
    info['diagnostic_build']=dict(compile_s=compile_s,sign_s=sign_s,tools=tools)
    info['diagnostic_note']='Executable exports HIAI_NDK_NNExecutor_RunSync; logs actual OH_NN return before existing status conversion. Engine binary unchanged.'
    write_json(out/'build.json',info)
    mark_diagnostic(out)
    return info


def mark_diagnostic(out):
    cases=read_json(Path(out)/'cases.json')
    cases['scope']='diagnostic'
    if 'DIAGNOSTIC' not in cases['measurement_boundary']:
        cases['measurement_boundary']+='; DIAGNOSTIC raw NNRuntime logging enabled; excluded from performance comparison'
    write_json(Path(out)/'cases.json',cases)


def prepare(source,out):
    source=Path(source).resolve(); out=Path(out).resolve(); out.mkdir(parents=True,exist_ok=False)
    info=reuse_build(source,out,diagnostic=True)
    shutil.copyfile(source/'cases.json',out/'cases.json')
    if info.get('diagnostic_probe_sha256'): mark_diagnostic(out)
    else: instrument(out)
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path); parser.add_argument('out',type=Path)
    args=parser.parse_args(); print(prepare(args.source,args.out))
