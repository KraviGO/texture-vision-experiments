"""python -m shared.lt.sweep <module>  -> runs every config of module.configs() not yet present in runs/<exp>/metrics.jsonl (resumable).
A config is a dict of CLI overrides for shared.lt.train (must contain exp, dataset, protocol; `tag` is derived if absent)."""
import importlib, json, sys, traceback, time

from . import train as T

from .run_paths import run_log


def done(exp):
    f = run_log(exp)
    return {json.loads(l)["tag"] for l in open(f)} if f.exists() else set()


def make_args(cfg):
    argv = []
    for k, v in cfg.items():
        if isinstance(v, bool):
            if v: argv.append(f"--{k}")
        elif isinstance(v, (list, tuple)): argv += [f"--{k}"] + [str(x) for x in v]
        else: argv += [f"--{k}", str(v)]
    a = T.parser().parse_args(argv); a.scale = tuple(a.scale)
    a.tag = a.tag or "__".join(str(x) for x in [a.exp, a.dataset, a.protocol, a.backbone, "{head}", a.mode, f"s{a.seed}"])
    return a


def count(mod):
    cfgs = importlib.import_module(f"sections.03_training.configs.{mod}").configs(); seen = {}; n = 0
    for c in cfgs:
        a = make_args(c); seen.setdefault(a.exp, done(a.exp))
        n += not all(a.tag.format(head=h) in seen[a.exp] for h in a.head.split(","))
    return n


def main(mod):
    cfgs = importlib.import_module(f"sections.03_training.configs.{mod}").configs()
    seen = {}
    todo = []
    for c in cfgs:
        a = make_args(c); seen.setdefault(a.exp, done(a.exp))
        if not all(a.tag.format(head=h) in seen[a.exp] for h in a.head.split(',')): todo.append(a)
    print(f"{mod}: {len(cfgs)} configs, {len(todo)} to run", flush=True)
    t0 = time.time()
    for i, a in enumerate(todo):
        try:
            r = T.run(a)
            print(f"[{i + 1}/{len(todo)} {time.time() - t0:.0f}s] {a.tag} val={r.get('val_acc', float('nan')):.4f} ({r['secs']:.0f}s)", flush=True)
        except Exception:
            print(f"FAILED {a.tag}\n{traceback.format_exc()}", flush=True)
            import torch; torch.cuda.empty_cache()


if __name__ == "__main__":
    print(count(sys.argv[2])) if sys.argv[1] == "--count" else main(sys.argv[1])
