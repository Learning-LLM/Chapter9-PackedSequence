"""Print every process group this layout builds, and check them against the rank formulas.

Runs on CPU over gloo, so it needs no GPUs — only as many processes as the
layout has ranks::

    torchrun --standalone --nproc-per-node 8 -m tools.check_parallel_groups \
        --tensor-model-parallel-size 2 --context-parallel-size 2 \
        --expert-model-parallel-size 2

Each rank reports its indices and the members of each of its groups; rank 0
prints them as one table and asserts the invariants the CP and MoE code rely on:

* ``rank == pp * dp*cp*tp + (dp * cp + cp_rank) * tp + tp_rank`` (``tp-cp-dp-pp``);
* ``dp * cp + cp_rank == edp * ep + ep_rank`` (expert parallelism is carved out
  of DP x CP);
* CP groups list their members in CP-rank order, which is the attention
  ring's order, and DP x CP groups are exactly the weight replicas;
* EP and EDP groups hold one TP index each, so the all-to-all and the expert
  gradient reduce never mix TP shards;
* each TP x EP group holds exactly one copy of every expert shard, listed
  ep-major and tp-minor, which is the order the dispatcher reshapes counts in.
"""

from __future__ import annotations

import argparse
import os

import torch.distributed as dist

from model import parallel_state as mpu

_GROUPS = {
    "tp": mpu.get_tensor_model_parallel_group,
    "cp": mpu.get_context_parallel_group,
    "dp": mpu.get_data_parallel_group,
    "dp_cp": lambda: mpu.get_data_parallel_group(with_context_parallel=True),
    "tp_cp": mpu.get_tensor_and_context_parallel_group,
    "pp": mpu.get_pipeline_model_parallel_group,
    "mp": mpu.get_model_parallel_group,
    "ep": mpu.get_expert_model_parallel_group,
    "edp": mpu.get_expert_data_parallel_group,
    "tp_ep": mpu.get_expert_tensor_and_model_parallel_group,
    "tp_ep_pp": mpu.get_expert_tensor_model_pipeline_parallel_group,
}


def _report() -> dict:
    return {
        "rank": dist.get_rank(),
        "tp": mpu.get_tensor_model_parallel_rank(),
        "cp": mpu.get_context_parallel_rank(),
        "dp": mpu.get_data_parallel_rank(),
        "dp_cp": mpu.get_data_parallel_rank(with_context_parallel=True),
        "pp": mpu.get_pipeline_model_parallel_rank(),
        "ep": mpu.get_expert_model_parallel_rank(),
        "edp": mpu.get_expert_data_parallel_rank(),
        "cp_ranks": mpu.get_context_parallel_global_ranks(),
        "groups": {
            name: dist.get_process_group_ranks(get()) for name, get in _GROUPS.items()
        },
    }


def _check(reports: list[dict], tp: int, cp: int, pp: int, ep: int) -> None:
    by_rank = {r["rank"]: r for r in reports}
    world = len(reports)
    dp = world // (tp * cp * pp)
    edp = dp * cp // ep

    for r in reports:
        assert r["dp_cp"] == r["dp"] * cp + r["cp"], r
        assert r["dp_cp"] == r["edp"] * ep + r["ep"], r
        assert r["rank"] == r["pp"] * dp * cp * tp + r["dp_cp"] * tp + r["tp"], r
        g = r["groups"]

        def members_share(name, *keys):
            for m in g[name]:
                for key in keys:
                    assert by_rank[m][key] == r[key], (name, key, r["rank"], m)

        members_share("tp", "pp", "dp", "cp")
        members_share("cp", "pp", "dp", "tp")
        members_share("dp", "pp", "cp", "tp")
        members_share("dp_cp", "pp", "tp")
        members_share("tp_cp", "pp", "dp")
        members_share("pp", "dp", "cp", "tp")
        members_share("mp", "dp", "cp")
        members_share("ep", "pp", "edp", "tp")
        members_share("edp", "pp", "ep", "tp")
        members_share("tp_ep", "pp", "edp")
        members_share("tp_ep_pp", "edp")

        sizes = {
            "tp": tp, "cp": cp, "dp": dp, "dp_cp": dp * cp, "tp_cp": tp * cp,
            "pp": pp, "mp": tp * pp,
            "ep": ep, "edp": edp, "tp_ep": tp * ep, "tp_ep_pp": tp * ep * pp,
        }
        for name, size in sizes.items():
            assert len(g[name]) == size, (name, r["rank"], g[name])

        # The ring sends to cp_ranks[(cp + 1) % cp_size]: group rank i must be CP rank i.
        assert r["cp_ranks"] == g["cp"], (r["rank"], r["cp_ranks"], g["cp"])
        for i, m in enumerate(g["cp"]):
            assert by_rank[m]["cp"] == i, (r["rank"], g["cp"])

        # Gathering over TP x EP must come back as [ep, tp]: group rank i is
        # (ep = i // tp, tp = i % tp).
        for i, m in enumerate(g["tp_ep"]):
            assert (by_rank[m]["ep"], by_rank[m]["tp"]) == (i // tp, i % tp), (r["rank"], g["tp_ep"])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tensor-model-parallel-size", type=int, default=1)
    p.add_argument("--pipeline-model-parallel-size", type=int, default=1)
    p.add_argument("--expert-model-parallel-size", type=int, default=1)
    p.add_argument("--context-parallel-size", type=int, default=1)
    args = p.parse_args()

    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    dist.init_process_group(backend="gloo")
    tp = args.tensor_model_parallel_size
    pp = args.pipeline_model_parallel_size
    ep = args.expert_model_parallel_size
    cp = args.context_parallel_size
    mpu.initialize_model_parallel(
        tp, pp, expert_model_parallel_size=ep, context_parallel_size=cp
    )

    reports = [None] * dist.get_world_size()
    dist.all_gather_object(reports, _report())

    if dist.get_rank() == 0:
        world = len(reports)
        dp = world // (tp * cp * pp)
        print(f"world={world} tp={tp} cp={cp} pp={pp} dp={dp} ep={ep} edp={dp * cp // ep}\n")
        indices = ("tp", "cp", "dp", "pp", "ep", "edp")
        header = f"{'rank':>4} " + " ".join(f"{k:>3}" for k in indices) + "  " + "  ".join(
            f"{name:<12}" for name in _GROUPS
        )
        print(header)
        for r in reports:
            groups = "  ".join(f"{str(r['groups'][name]):<12}" for name in _GROUPS)
            print(f"{r['rank']:>4} " + " ".join(f"{r[k]:>3}" for k in indices) + f"  {groups}")
        _check(reports, tp, cp, pp, ep)
        print("\n[ok] every group matches the dense and expert rank formulas")

    mpu.destroy_model_parallel()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
