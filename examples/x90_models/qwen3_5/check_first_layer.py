"""Capture/export/compare Qwen3.5-0.8B's first layer at B=1, T=64.

This diagnostic exposes intermediate values as one flattened FP16 output for
the existing run_graph executable. It requires local model weights and actual
prefill embeddings. Generated weights and tensor dumps belong in output/.
The explicit stage decomposition is specific to the 16-head, D=128 model.
"""
import argparse
import dataclasses
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from cann_local_lm.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from cann_local_lm.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM, load_qwen3_5_weights

class Diagnostic(torch.nn.Module):

    def __init__(self, layer):
        super().__init__()
        self.layer = layer


    def stages(self, x):
        l = self.layer
        m = l.linear_attn
        n = l.input_layernorm(x)
        qkv = m.in_proj_qkv(n).transpose(1, 2)
        z = m.in_proj_z(n).reshape(64 * 16, 128)
        b = m.in_proj_b(n)
        a = m.in_proj_a(n)
        conv_input = torch.cat([torch.zeros(1, 6144, 4, dtype=x.dtype, device=x.device), qkv], dim=-1)
        conv = m.conv1d(conv_input)[:, :, :68][:, :, -64:]
        activated = F.silu(conv).transpose(1, 2)
        q, k, v = torch.split(activated, [2048, 2048, 2048], dim=-1)
        q = torch.ops.cann_local_lm.l2norm(q.reshape(64, 16, 128), dim=-1, eps=1e-06)
        k = torch.ops.cann_local_lm.l2norm(k.reshape(64, 16, 128), dim=-1, eps=1e-06)
        v = v.reshape(64, 16, 128)
        beta = b.sigmoid().reshape(64, 16)
        g = (m.A_log.float().exp() * F.softplus(a.float() + m.dt_bias) * -1).reshape(64, 16)
        state = torch.zeros(1, 16, 128, 128, dtype=x.dtype, device=x.device)
        length = torch.tensor([64], dtype=torch.int32, device=x.device)
        core, final = torch.ops.cann_local_lm.chunk_gated_delta_rule(q, k, v, beta=beta, initial_state=state, actual_seq_lengths=length, g=g, scale=128 ** (-0.5))
        core2 = core.reshape(-1, 128)
        norm, _ = torch.ops.cann_local_lm.rms_norm(core2, m.norm.weight, epsilon=m.norm.variance_epsilon)
        gate = F.silu(z.float())
        gated = (norm * gate).to(x.dtype)
        projected = m.out_proj(gated.reshape(1, 64, 2048))
        residual = x + projected
        postnorm = l.post_attention_layernorm(residual)
        mlp = l.mlp(postnorm)
        hidden = residual + mlp
        return dict(norm_in=n, qkv=qkv, z=z, a=a, b=b, conv=conv, activated=activated, q=q, k=k, v=v, beta=beta, g=g, core=core, final=final, norm=norm, gate=gate, gated=gated, projected=projected, residual=residual, postnorm=postnorm, mlp=mlp, hidden=hidden)

    def forward(self, x):
        return torch.cat([v.reshape(-1).to(x.dtype) for v in self.stages(x).values()])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('capture', 'export', 'compare'))
    p.add_argument('root', type=Path)
    p.add_argument('--hf', type=Path)
    p.add_argument('--input', type=Path, help='Raw FP16 embeddings, shape [1,64,1024]')
    p.add_argument('--actual', type=Path, help='run_graph output.bin')
    p.add_argument('--report', type=Path)
    args = p.parse_args()
    root = args.root
    root.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(8)
    if args.mode == 'compare':
        if args.actual is None or args.report is None:
            p.error('compare requires --actual and --report')
        stages = json.loads((root / 'stages.json').read_text())
        actual = np.fromfile(args.actual, np.float16).astype(np.float32)
        if actual.size != sum((m['count'] for m in stages.values())) or not np.isfinite(actual).all():
            raise ValueError('Incorrect output size or nonfinite device output')
        report = {}
        for name, meta in stages.items():
            expected = np.fromfile(root / (name + '.bin'), meta['dtype']).astype(np.float32)
            got = actual[meta['offset']:meta['offset'] + meta['count']]
            difference = expected - got
            denominator = float(np.linalg.norm(expected) * np.linalg.norm(got))
            report[name] = {'max_abs': float(np.max(np.abs(difference))), 'rmse': float(np.sqrt(np.mean(difference ** 2))), 'cosine': float(np.dot(expected, got) / denominator) if denominator else None}
            print(name, report[name])
        args.report.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        return
    if args.mode == 'capture':
        if args.hf is None or args.input is None:
            p.error('capture requires --hf and --input')
        cfg = Qwen3_5TextConfig.from_pretrained(str(args.hf))
        model = Qwen3_5ForCausalLM(cfg).half().eval()
        load_qwen3_5_weights(model, str(args.hf), dtype=torch.float16)
        module = Diagnostic(model.model.layers[0]).eval()
        x = torch.from_numpy(np.fromfile(args.input, np.float16).reshape(1, 64, 1024))
        with torch.inference_mode():
            stages = module.stages(x)
        torch.save({'config': dataclasses.asdict(cfg), 'state': module.state_dict()}, root / 'layer.pt')
        x.numpy().tofile(root / 'input0.bin')
        meta = {}
        offset = 0
        for name, v in stages.items():
            v = v.detach().contiguous()
            v.numpy().tofile(root / (name + '.bin'))
            meta[name] = {'shape': list(v.shape), 'dtype': str(v.numpy().dtype), 'offset': offset, 'count': v.numel()}
            offset += v.numel()
        np.concatenate([v.detach().half().numpy().ravel() for v in stages.values()]).tofile(root / 'expected.bin')
        (root / 'stages.json').write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
        print('CAPTURED', offset * 2, flush=True)
    else:
        import torch_delegate as td
        from cann_local_lm.converter.export.ge_converters import register_ge_converters
        from cann_local_lm.converter.export.epair_utils import consolidated_weights_save
        payload = torch.load(root / 'layer.pt', weights_only=True)
        cfg = Qwen3_5TextConfig(**payload['config'])
        cfg.num_hidden_layers = 1
        module = Diagnostic(Qwen3_5ForCausalLM(cfg).half().eval().model.layers[0]).eval()
        module.load_state_dict(payload['state'])
        x = torch.from_numpy(np.fromfile(root / 'input0.bin', np.float16).reshape(1, 64, 1024))
        with td.lite_export_context(td.LiteConfig(target_soc='KirinX90')):
            register_ge_converters()
            ep = torch.export.export(module, (x,))
            content = td.export_to_epair(ep)
            assert content.manifest.cpu_nodes == 0
            consolidated_weights_save(content, root / 'export', max_file_size=1024 ** 3)
        print('EXPORTED', flush=True)

if __name__ == '__main__':
    main()
