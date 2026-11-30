"""KirinX90 custom operator adapters. Requires cann_local_lm_x90_simple OPP."""
import math


def shape(x):
    dims = list(x.desc.shape.dim)
    if not dims or any(d < 0 for d in dims):
        dims = list(x.symsize or [])
    if not dims or any(not isinstance(d, int) or d <= 0 for d in dims):
        raise ValueError("X90 operators require positive static dimensions")
    return dims


def _check_dtype(x):
    from torchair.ge import DataType
    if x.dtype not in (DataType.DT_FLOAT16, DataType.DT_FLOAT):
        raise ValueError("X90 simple operators require FP16 or FP32")


def _node(kind, inputs, attrs, dims):
    import torch
    from torchair.ge._ge_graph import Tensor, get_default_ge_graph, get_invalid_desc, next_unique_name
    from torchair.ge import DataType
    x = inputs[0][1]
    _check_dtype(x)
    node = get_default_ge_graph().op.add()
    node.type, node.name = kind, next_unique_name(None, kind)
    for name, value in inputs:
        node.input.append(value.tensor if value is not None else "")
        node.input_desc.add().CopyFrom(value.desc if value is not None else get_invalid_desc())
        node.input_desc[-1].name = name
    for name, value in attrs.items():
        if isinstance(value, int):
            node.attr[name].i = value
        else:
            node.attr[name].f = value
    node.output_desc.add().CopyFrom(x.desc)
    node.output_desc[0].name = "y"
    node.output_desc[0].shape.dim[:] = dims
    result = Tensor(node)
    dtype = torch.float16 if x.dtype == DataType.DT_FLOAT16 else torch.float32
    result.set_meta(torch.empty(dims, dtype=dtype, device="meta"))
    return result


def swish(x, *, meta_outputs=None):
    return _node("X90Swish", [("x", x)], {}, shape(x))


def softplus(x, beta=1, threshold=20, *, meta_outputs=None):
    beta, threshold = float(beta), float(threshold)
    if not math.isfinite(beta) or beta <= 0 or not math.isfinite(threshold):
        raise ValueError("Softplus requires finite beta > 0 and finite threshold")
    return _node("X90Softplus", [("x", x)], dict(beta=beta, threshold=threshold), shape(x))


def l2_normalize(x, dim=-1, eps=1e-6, *, meta_outputs=None):
    dims = shape(x)
    if not isinstance(dim, int) or not -len(dims) <= dim < len(dims):
        raise ValueError("L2Normalize axis outside input rank")
    if dims[dim] > 256 or not math.isfinite(eps) or eps <= 0:
        raise ValueError("X90 L2Normalize requires axis width <= 256 and finite eps > 0")
    return _node("X90L2Normalize", [("x", x)], dict(axis=dim, eps=float(eps)), dims)


def _scalar(value):
    if isinstance(value, (tuple, list)):
        if len(value) != 1:
            raise ValueError("Expected one-dimensional convolution attributes")
        value = value[0]
    return int(value)


def depthwise_conv1d(x, weight, bias=None, stride=(1,), padding=(0,),
                     dilation=(1,), groups=1, *, meta_outputs=None):
    dims, wdims = shape(x), shape(weight)
    s, p, d = map(_scalar, (stride, padding, dilation))
    if len(dims) != 3 or wdims != [dims[1], 1, 4] or groups != dims[1]:
        raise ValueError("X90 depthwise Conv1D requires [B,C,L], [C,1,4], groups=C")
    if s != 1 or d != 1 or p not in (0, 3) or dims[2] + 2 * p < 4:
        raise ValueError("X90 depthwise Conv1D requires stride=dilation=1, padding=0/3, L+2p>=4")
    if weight.dtype != x.dtype or (bias is not None and
                                  (shape(bias) != [dims[1]] or bias.dtype != x.dtype)):
        raise ValueError("Conv1D weight/bias must match input dtype and bias must have shape [C]")
    output = [dims[0], dims[1], dims[2] + 2 * p - 3]
    return _node("X90DepthwiseConv1D", [("x", x), ("weight", weight), ("bias", bias)],
                 dict(padding=p), output)
