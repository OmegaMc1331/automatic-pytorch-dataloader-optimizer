from __future__ import annotations

import json
import os
import socket
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from apdo.distributed import optimize_distributed


class ControlledGlooDataset(Dataset):
    def __init__(
        self,
        size: int = 128,
        feature_dim: int = 16,
        *,
        item_work_ms: float = 0.0,
        rank_delay_ms: float = 0.0,
        slow_rank: int | None = None,
        rank: int = 0,
        stochastic: bool = False,
    ) -> None:
        gen = torch.Generator().manual_seed(42)
        self.features = torch.randn(size, feature_dim, generator=gen)
        self.labels = torch.randint(0, 2, (size,), generator=gen).to(torch.float32)
        self.item_work_s = item_work_ms / 1000.0
        self.rank_delay_s = (
            rank_delay_ms / 1000.0 if slow_rank is not None and rank == slow_rank else 0.0
        )
        self.stochastic = stochastic

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, index: int):
        delay = self.item_work_s + self.rank_delay_s
        if delay > 0.0:
            time.sleep(delay)
        x = self.features[index]
        if self.stochastic:
            x = x + torch.randn_like(x) * 0.01
        return x, self.labels[index]


class GlooDdpNet(nn.Module):
    def __init__(self, feature_dim: int = 16) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(feature_dim, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def _ddp_step_factory():
    torch.manual_seed(2026)
    model = DistributedDataParallel(GlooDdpNet())
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    loss_fn = nn.BCEWithLogitsLoss()

    def step(batch) -> None:
        x, y = batch
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()

    return step


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _probe_group(rank: int, world_size: int) -> bool:
    t = torch.tensor([rank + 1], dtype=torch.int64)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return int(t.item()) == world_size * (world_size + 1) // 2


def _worker(rank: int, world_size: int, port: int, out_dir_str: str) -> None:
    torch.set_num_threads(1)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["LOCAL_WORLD_SIZE"] = str(world_size)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    out = Path(out_dir_str)
    try:
        # 1. Search strategy comparison (grid vs adaptive vs efficient) on nw0-favorable workload
        ds_fast = ControlledGlooDataset(size=128, rank=rank)
        strategy_results: dict[str, dict[str, Any]] = {}
        for strategy in ("grid", "adaptive", "efficient"):
            sampler = DistributedSampler(ds_fast, num_replicas=world_size, rank=rank, shuffle=True)
            loader = DataLoader(ds_fast, batch_size=16, sampler=sampler, num_workers=1)
            res = optimize_distributed(
                loader,
                backend="gloo",
                device="cpu",
                search_strategy=strategy,
                recommendation_policy="performance",
                max_workers=2,
                max_total_workers=4,
                max_batches=None,
                warmup_runs=1,
                rounds=2,
                validation_rounds=10,
                planned_epochs=50,
                seed=42,
            )
            usable = _probe_group(rank, world_size)
            if rank == 0:
                p = out / "efficient-search" / f"gloo_w{world_size}_{strategy}.json"
                p.parent.mkdir(parents=True, exist_ok=True)
                res.to_json(p)
                strategy_results[strategy] = {
                    "duration_s": res.duration_s,
                    "best_config": res.best_config.to_dict(),
                    "validation_status": res.validation.status,
                    "valid_pairs": res.validation.valid_pairs,
                    "measured_count": res.search_trace.measured_count if res.search_trace else 0,
                    "pruned_count": res.search_trace.pruned_count if res.search_trace else 0,
                    "group_usable_after": usable,
                }

        # 2. Profitable policy (full-epoch, 50-epoch horizon) on nw=1 baseline -> nw=0
        sampler_p = DistributedSampler(ds_fast, num_replicas=world_size, rank=rank, shuffle=True)
        loader_p = DataLoader(ds_fast, batch_size=16, sampler=sampler_p, num_workers=1)
        res_prof = optimize_distributed(
            loader_p,
            backend="gloo",
            device="cpu",
            search_strategy="efficient",
            recommendation_policy="profitable",
            planned_epochs=50,
            max_workers=2,
            max_total_workers=4,
            max_batches=None,
            warmup_runs=1,
            rounds=2,
            validation_rounds=10,
            seed=42,
        )
        usable_prof = _probe_group(rank, world_size)
        if rank == 0:
            p = out / "economics" / f"gloo_w{world_size}_profitable.json"
            p.parent.mkdir(parents=True, exist_ok=True)
            res_prof.to_json(p)

        # 3. Rank-imbalance controlled workload (rank 1 intentionally delayed)
        ds_imb = ControlledGlooDataset(
            size=64, item_work_ms=0.2, rank_delay_ms=3.0, slow_rank=1, rank=rank
        )
        sampler_imb = DistributedSampler(ds_imb, num_replicas=world_size, rank=rank, shuffle=False)
        loader_imb = DataLoader(ds_imb, batch_size=8, sampler=sampler_imb, num_workers=0)
        res_imb = optimize_distributed(
            loader_imb,
            backend="gloo",
            device="cpu",
            search_strategy="efficient",
            max_workers=1,
            max_batches=None,
            warmup_runs=0,
            rounds=1,
            validation=False,
            seed=42,
        )
        if rank == 0:
            p = out / "global-measurement" / f"gloo_w{world_size}_rank_imbalance.json"
            p.parent.mkdir(parents=True, exist_ok=True)
            res_imb.to_json(p)

        # 4. Stochastic DDP training + post-APDO continuation
        ds_ddp = ControlledGlooDataset(size=64, stochastic=True, rank=rank)
        sampler_ddp = DistributedSampler(ds_ddp, num_replicas=world_size, rank=rank, shuffle=True)
        loader_ddp = DataLoader(ds_ddp, batch_size=8, sampler=sampler_ddp, num_workers=0)
        res_ddp = optimize_distributed(
            loader_ddp,
            backend="gloo",
            device="cpu",
            mode="training",
            allow_experimental_training=True,
            training_step_factory=_ddp_step_factory,
            epochs=1,
            max_workers=1,
            max_batches=None,
            warmup_runs=0,
            rounds=1,
            training_rounds=1,
            validation=False,
            seed=42,
        )
        # Continue real DDP training after return
        rec_loader = res_ddp.build_dataloader()
        torch.manual_seed(999)
        cont_model = DistributedDataParallel(GlooDdpNet())
        cont_opt = torch.optim.SGD(cont_model.parameters(), lr=0.01)
        loss_fn = nn.BCEWithLogitsLoss()
        cont_steps = 0
        for x, y in rec_loader:
            cont_opt.zero_grad(set_to_none=True)
            loss = loss_fn(cont_model(x), y)
            loss.backward()
            cont_opt.step()
            cont_steps += 1
        param_checksum = round(
            float(sum(p.detach().sum().item() for p in cont_model.parameters())), 6
        )
        all_checksums = [None for _ in range(world_size)]
        dist.all_gather_object(all_checksums, param_checksum)
        if rank == 0:
            p = out / "ddp" / f"gloo_w{world_size}_ddp_training.json"
            p.parent.mkdir(parents=True, exist_ok=True)
            res_ddp.to_json(p)
            (out / "ddp" / f"gloo_w{world_size}_ddp_continuation.json").write_text(
                json.dumps(
                    {
                        "world_size": world_size,
                        "continuation_steps_per_rank": cont_steps,
                        "param_checksums_by_rank": all_checksums,
                        "parameters_synchronized": len(set(all_checksums)) == 1,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )

        # 5. 20-run consecutive distributed Gloo stress qualification (§57)
        ds_stress = ControlledGlooDataset(size=64, rank=rank)
        stress_runs: list[dict[str, Any]] = []
        for idx in range(20):
            s_sampler = DistributedSampler(
                ds_stress, num_replicas=world_size, rank=rank, shuffle=False
            )
            s_loader = DataLoader(ds_stress, batch_size=8, sampler=s_sampler, num_workers=0)
            t0 = time.perf_counter()
            s_res = optimize_distributed(
                s_loader,
                backend="gloo",
                device="cpu",
                max_workers=1,
                max_batches=4,
                warmup_runs=0,
                rounds=1,
                validation=False,
                seed=200 + idx,
            )
            ok_after = _probe_group(rank, world_size)
            stress_runs.append(
                {
                    "run_index": idx,
                    "duration_s": round(time.perf_counter() - t0, 4),
                    "best_config": s_res.best_config.to_dict(),
                    "protocol_version": s_res.distributed["protocol_version"],
                    "group_usable_after": ok_after,
                }
            )
        if rank == 0:
            (out / "stress").mkdir(parents=True, exist_ok=True)
            (out / "stress" / f"gloo_w{world_size}_stress20.json").write_text(
                json.dumps(
                    {
                        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
                        "backend": "gloo",
                        "world_size": world_size,
                        "planned_runs": 20,
                        "completed_runs": len(stress_runs),
                        "failures": 0,
                        "all_groups_usable_after": all(
                            r["group_usable_after"] for r in stress_runs
                        ),
                        "mean_duration_s": round(
                            sum(r["duration_s"] for r in stress_runs) / len(stress_runs), 4
                        ),
                        "max_duration_s": max(r["duration_s"] for r in stress_runs),
                        "runs": stress_runs,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            (out / "gloo").mkdir(parents=True, exist_ok=True)
            (out / "gloo" / f"summary_w{world_size}.json").write_text(
                json.dumps(
                    {
                        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
                        "backend": "gloo",
                        "world_size": world_size,
                        "strategy_comparison": strategy_results,
                        "profitable_run": {
                            "duration_s": res_prof.duration_s,
                            "validation_status": res_prof.validation.status,
                            "valid_pairs": res_prof.validation.valid_pairs,
                            "adoption_decision": res_prof.adoption_decision,
                            "best_config": res_prof.best_config.to_dict(),
                            "group_usable_after": usable_prof,
                        },
                        "rank_imbalance": res_imb.distributed["global_measurement"]["recommended"],
                        "ddp_parameters_synchronized": len(set(all_checksums)) == 1,
                        "stress20_completed": len(stress_runs),
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            print("Gloo v1.2.0 qualification complete!", flush=True)
    finally:
        dist.destroy_process_group()


def main() -> None:
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(variable, "1")
    port = _free_port()
    out_dir = str(Path("benchmarks/evidence-v1.2.0").resolve())
    mp.spawn(_worker, args=(2, port, out_dir), nprocs=2, join=True)


if __name__ == "__main__":
    main()
