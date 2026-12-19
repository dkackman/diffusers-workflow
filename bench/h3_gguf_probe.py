"""Header check of leejet's MiniMax-H3 GGUFs against diffusers' single-file converter (#2031, stage S2 of #2014).

A measurement probe, not engine code. It downloads no weights: each file's GGUF header
(metadata and tensor table) is read over HTTP range requests, a few MB at most, and
diffusers' own `convert_minimax_h3_transformer_checkpoint_to_diffusers` is run on meta
tensors of the header's shapes. The converted keys and shapes are then compared with a
`MiniMaxH3Transformer3DModel` built on the meta device from the repo's config.

`header URL [URL ...] --out FILE` writes one JSON record:

- per file: GGUF version, tensor count, metadata (scalars only), the quant type of
  every tensor (a histogram, and per key pattern with block numbers folded to `N`), the
  types diffusers' GGUF loader does not support, and the converter fit: keys the model
  wants and the file lacks, keys the file has and the model doesn't, shape mismatches,
  and whether the converter refuses the file (a pruned `adaln_t_table`);
- the qkv layout: `stacked` and `interleaved` have the same keys and shapes, so the
  header can't tell them apart (the converter says so); the record gives the qkv shape
  and the converter's default, and the A/B's picture is what confirms it;
- `pruned_vs_full`: for every file after the first, the key patterns it drops, adds or
  reshapes relative to the first.

`fits` is the stop rule of #2014's plan: every model key present, none unexpected, no
shape mismatch, every quant type supported, and no converter refusal.

usage: venv/bin/python bench/h3_gguf_probe.py header \\
           https://huggingface.co/leejet/MiniMax-H3-GGUF/resolve/main/minimax_h3_ref2va-Q4_K_M.gguf \\
           .../minimax_h3_ref2va_pruned-Q4_K_M.gguf .../minimax_h3_ref2va_pruned-Q2_K_M.gguf \\
           --out bench/records/h3-gguf-header.json
"""

import argparse
import collections
import json
import re
import struct
import sys
import urllib.request

H3_REPO = "MiniMaxAI/MiniMax-H3"
H3_CONFIG_SUBFOLDER = "transformer"
CHUNK = 1 << 20
MAX_HEADER = 64 << 20
USER_AGENT = "dw-bench-probe/1"

# GGUF metadata value types (gguf spec).
_SCALARS = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    7: "<?",
    10: "<Q",
    11: "<q",
    12: "<d",
}
_STRING, _ARRAY = 8, 9


class RangeReader:
    """Reads a remote file front to back, fetching it in ranges as the parser asks."""

    def __init__(self, url):
        self.url = url
        self.buf = b""
        self.pos = 0
        self.total = None

    def _fetch_to(self, end):
        while len(self.buf) < end:
            if len(self.buf) >= MAX_HEADER:
                raise RuntimeError(f"header larger than {MAX_HEADER} bytes: {self.url}")
            start = len(self.buf)
            stop = start + max(CHUNK, end - start) - 1
            req = urllib.request.Request(
                self.url,
                headers={"Range": f"bytes={start}-{stop}", "User-Agent": USER_AGENT},
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                if resp.status != 206:
                    raise RuntimeError(
                        f"server ignored the range request ({resp.status}): {self.url}"
                    )
                rng = resp.headers.get("Content-Range", "")
                if "/" in rng and rng.rsplit("/", 1)[1].isdigit():
                    self.total = int(rng.rsplit("/", 1)[1])
                data = resp.read()
            if not data:
                raise RuntimeError(f"empty range at {start}: {self.url}")
            self.buf += data

    def read(self, n):
        self._fetch_to(self.pos + n)
        out = self.buf[self.pos : self.pos + n]
        self.pos += n
        return out

    def unpack(self, fmt):
        return struct.unpack(fmt, self.read(struct.calcsize(fmt)))[0]

    def string(self):
        return self.read(self.unpack("<Q")).decode("utf-8", "replace")


def _value(reader, vtype):
    if vtype in _SCALARS:
        return reader.unpack(_SCALARS[vtype])
    if vtype == _STRING:
        return reader.string()
    if vtype == _ARRAY:
        item_type = reader.unpack("<I")
        count = reader.unpack("<Q")
        items = [_value(reader, item_type) for _ in range(count)]
        return items if count <= 16 else f"<array of {count}>"
    raise ValueError(f"unknown GGUF value type {vtype}")


def read_header(url):
    """The GGUF header of `url`: version, metadata and the tensor table (name, torch shape, type)."""
    reader = RangeReader(url)
    if reader.read(4) != b"GGUF":
        raise ValueError(f"not a GGUF file: {url}")
    version = reader.unpack("<I")
    n_tensors = reader.unpack("<Q")
    n_kv = reader.unpack("<Q")
    metadata = {}
    for _ in range(n_kv):
        key = reader.string()
        metadata[key] = _value(reader, reader.unpack("<I"))
    tensors = []
    for _ in range(n_tensors):
        name = reader.string()
        n_dims = reader.unpack("<I")
        dims = [reader.unpack("<Q") for _ in range(n_dims)]
        ggml_type = reader.unpack("<I")
        reader.unpack("<Q")  # data offset
        # GGUF lists dims innermost first; torch's shape is the reverse.
        tensors.append({"name": name, "shape": list(reversed(dims)), "type": ggml_type})
    return {
        "url": url,
        "file_bytes": reader.total,
        "header_bytes": reader.pos,
        "gguf_version": version,
        "metadata": metadata,
        "tensors": tensors,
    }


def pattern(key):
    return re.sub(r"\.\d+\.", ".N.", key)


def _type_name(ggml_type):
    import gguf

    try:
        return gguf.GGMLQuantizationType(ggml_type).name
    except ValueError:
        return f"unknown({ggml_type})"


def model_state_shapes():
    """The keys and shapes `MiniMaxH3Transformer3DModel` loads, built on the meta device."""
    import torch
    from diffusers import MiniMaxH3Transformer3DModel

    config = MiniMaxH3Transformer3DModel.load_config(
        H3_REPO, subfolder=H3_CONFIG_SUBFOLDER
    )
    with torch.device("meta"):
        model = MiniMaxH3Transformer3DModel.from_config(config)
    return config, {k: list(v.shape) for k, v in model.state_dict().items()}


def converter_fit(header, config, model_shapes):
    """Run diffusers' H3 converter on meta tensors of the header's shapes and diff the result."""
    import torch
    from diffusers.loaders.single_file_utils import (
        convert_minimax_h3_transformer_checkpoint_to_diffusers,
    )

    checkpoint = {
        t["name"]: torch.empty(t["shape"], device="meta") for t in header["tensors"]
    }
    try:
        converted = convert_minimax_h3_transformer_checkpoint_to_diffusers(
            dict(checkpoint), config=config
        )
    except (
        Exception
    ) as exc:  # the converter's own refusal (a pruned file) is the finding
        return {"refused": f"{type(exc).__name__}: {exc}", "converted": False}
    shapes = {k: list(v.shape) for k, v in converted.items()}
    missing = sorted(set(model_shapes) - set(shapes))
    unexpected = sorted(set(shapes) - set(model_shapes))
    mismatched = sorted(
        (k, shapes[k], model_shapes[k])
        for k in set(shapes) & set(model_shapes)
        if shapes[k] != model_shapes[k]
    )
    return {
        "refused": None,
        "converted": True,
        "missing": missing,
        "unexpected": unexpected,
        "shape_mismatches": [
            {"key": k, "file": f, "model": m} for k, f, m in mismatched
        ],
    }


def summarize(header, config, model_shapes):
    from diffusers.quantizers.gguf.utils import SUPPORTED_GGUF_QUANT_TYPES

    supported = {int(t) for t in SUPPORTED_GGUF_QUANT_TYPES} | {
        0,
        1,
    }  # F32 and F16 load as plain tensors
    by_type = collections.Counter(_type_name(t["type"]) for t in header["tensors"])
    by_pattern = collections.defaultdict(collections.Counter)
    for t in header["tensors"]:
        by_pattern[pattern(t["name"])][_type_name(t["type"])] += 1
    unsupported = sorted(
        {_type_name(t["type"]) for t in header["tensors"] if t["type"] not in supported}
    )
    qkv = [t for t in header["tensors"] if t["name"].endswith(".attn.qkv_proj.weight")]
    fit = converter_fit(header, config, model_shapes)
    fits = (
        fit["converted"]
        and not fit["missing"]
        and not fit["unexpected"]
        and not fit["shape_mismatches"]
    ) and not unsupported
    return {
        "url": header["url"],
        "file_bytes": header["file_bytes"],
        "header_bytes": header["header_bytes"],
        "gguf_version": header["gguf_version"],
        "metadata": {
            k: v
            for k, v in header["metadata"].items()
            if not isinstance(v, str) or len(v) < 400
        },
        "tensor_count": len(header["tensors"]),
        "quant_types": dict(by_type.most_common()),
        "quant_types_by_pattern": {p: dict(c) for p, c in sorted(by_pattern.items())},
        "unsupported_quant_types": unsupported,
        "key_prefixes": sorted({t["name"].split(".", 1)[0] for t in header["tensors"]}),
        "qkv": {
            "tensors": len(qkv),
            "shape": qkv[0]["shape"] if qkv else None,
            "types": sorted({_type_name(t["type"]) for t in qkv}),
            "layout": "not determinable from the header: stacked and interleaved share keys and shapes; "
            "the converter's default is 'stacked' (its docstring: every published single file and the GGUFs "
            "derived from it)",
        },
        "converter": fit,
        "fits": bool(fits),
    }


def compare(base, other):
    """What `other` drops, adds or reshapes relative to `base`, by key pattern."""
    b = {t["name"]: t for t in base["tensors"]}
    o = {t["name"]: t for t in other["tensors"]}

    def folded(keys):
        return dict(collections.Counter(pattern(k) for k in keys).most_common())

    return {
        "file": other["url"].rsplit("/", 1)[-1],
        "dropped": folded(sorted(set(b) - set(o))),
        "added": {k: o[k]["shape"] for k in sorted(set(o) - set(b))},
        "reshaped": folded(
            k for k in set(b) & set(o) if b[k]["shape"] != o[k]["shape"]
        ),
        "reshaped_examples": {
            k: {"full": b[k]["shape"], "pruned": o[k]["shape"]}
            for k in sorted(
                k for k in set(b) & set(o) if b[k]["shape"] != o[k]["shape"]
            )[:8]
        },
    }


def cmd_header(args):
    config, model_shapes = model_state_shapes()
    headers = [read_header(url) for url in args.urls]
    record = {
        "converter_repo": H3_REPO,
        "converter_config_subfolder": H3_CONFIG_SUBFOLDER,
        "model_keys": len(model_shapes),
        "files": [summarize(h, config, model_shapes) for h in headers],
        "pruned_vs_full": [compare(headers[0], h) for h in headers[1:]],
    }
    import diffusers
    import gguf

    record["versions"] = {
        "diffusers": diffusers.__version__,
        "gguf": getattr(gguf, "__version__", None),
    }
    text = json.dumps(record, indent=2, default=str)
    if args.out:
        with open(args.out, "w") as fh:
            fh.write(text + "\n")
    for f in record["files"]:
        print(
            "RECORD "
            + json.dumps(
                {
                    "file": f["url"].rsplit("/", 1)[-1],
                    "fits": f["fits"],
                    "tensors": f["tensor_count"],
                    "quant_types": f["quant_types"],
                    "refused": f["converter"]["refused"],
                    "missing": len(f["converter"].get("missing", [])),
                    "unexpected": len(f["converter"].get("unexpected", [])),
                    "mismatched": len(f["converter"].get("shape_mismatches", [])),
                }
            )
        )
    return 0 if record["files"] and record["files"][0]["fits"] else 1


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    header = sub.add_parser(
        "header",
        help="read GGUF headers over HTTP and check them against the converter",
    )
    header.add_argument(
        "urls", nargs="+", help="the full file first; the others are compared with it"
    )
    header.add_argument("--out", help="write the JSON record here")
    header.set_defaults(func=cmd_header)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
