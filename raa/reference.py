from dataclasses import dataclass
from typing import Any, Dict, List

import torch
import torch.nn.functional as F


DISTANCE_CHOICES = ["cosine"]
INIT_METHOD_CHOICES = ["fps"]


@dataclass
class ReferencePointConfig:
    num_points: int
    distance: str
    top_k: int
    temperature: float
    momentum: float
    init_method: str


class ReferencePointSet:
    def __init__(self, config: ReferencePointConfig, seed: int):
        self.config = config
        self.seed = int(seed)
        self.reference_points: torch.Tensor | None = None
        self._init_buffer: List[torch.Tensor] = []
        self.init_buffer_count = 0
        self.num_init_batches = 0
        self.num_update_batches = 0
        self.num_replay_updates = 0

    @property
    def is_initialized(self) -> bool:
        return self.reference_points is not None

    def maybe_initialize(self, vectors: torch.Tensor) -> tuple[Dict[str, Any], List[torch.Tensor]]:
        x = self._as_float(vectors, detach=True)
        self._init_buffer.append(x)
        self.init_buffer_count += int(x.shape[0])
        self.num_init_batches += 1
        payload = {
            "event": "init_buffer",
            "num_vectors": int(x.shape[0]),
            "init_buffer_count": int(self.init_buffer_count),
            "target_num_points": int(self.config.num_points),
            "initialized": False,
        }
        if self.init_buffer_count < self.config.num_points:
            return payload, []
        pool = torch.cat(self._init_buffer, dim=0)
        choose_n = min(int(self.config.num_points), int(pool.shape[0]))
        indices = self._select_init_indices(pool, choose_n)
        refs = self._normalize_if_needed(pool[indices])
        self.reference_points = refs.detach().cpu()
        replay_batches = list(self._init_buffer)
        self._init_buffer = []
        self.init_buffer_count = 0
        payload.update(
            {
                "event": "init_complete",
                "initialized": True,
                "num_reference_points": int(self.reference_points.shape[0]),
                "num_replay_batches": int(len(replay_batches)),
            }
        )
        return payload, replay_batches

    def finalize_partial_initialization(self) -> tuple[Dict[str, Any] | None, List[torch.Tensor]]:
        if self.is_initialized or not self._init_buffer:
            return None, []
        pool = torch.cat(self._init_buffer, dim=0)
        choose_n = min(int(self.config.num_points), int(pool.shape[0]))
        indices = self._select_init_indices(pool, choose_n)
        refs = self._normalize_if_needed(pool[indices])
        self.reference_points = refs.detach().cpu()
        replay_batches = list(self._init_buffer)
        self._init_buffer = []
        self.init_buffer_count = 0
        return {
            "event": "partial_init_complete",
            "initialized": True,
            "num_reference_points": int(self.reference_points.shape[0]),
            "num_replay_batches": int(len(replay_batches)),
        }, replay_batches

    def update(self, vectors: torch.Tensor, replay: bool = False) -> Dict[str, Any]:
        if self.reference_points is None:
            raise RuntimeError("Reference points are not initialized.")
        analysis = self.analyze(vectors, detach=True)
        refs = analysis["reference_points"]
        targets, weight_sums = _compute_reference_targets(
            x=analysis["vectors"],
            ref_points=refs,
            knn_idx=analysis["knn_idx"],
            weights=analysis["weights"],
        )
        mask = weight_sums > 0
        if mask.any():
            refs[mask] = float(self.config.momentum) * refs[mask] + (1.0 - float(self.config.momentum)) * targets[mask]
            refs = self._normalize_if_needed(refs)
        self.reference_points = refs.detach().cpu()
        self.num_update_batches += 1
        if replay:
            self.num_replay_updates += 1
        return {
            "event": "replay_update" if replay else "update",
            "num_vectors": int(analysis["vectors"].shape[0]),
            "num_reference_points": int(refs.shape[0]),
            "support_mean": float(analysis["support"].mean().item()),
            "support_max": float(analysis["support"].max().item()),
            "support_min": float(analysis["support"].min().item()),
            "support_std": float(analysis["support"].std(unbiased=False).item()),
        }

    def analyze(self, vectors: torch.Tensor, detach: bool = False) -> Dict[str, torch.Tensor]:
        if self.reference_points is None:
            raise RuntimeError("Reference points are not initialized.")
        x = self._as_float(vectors, detach=detach)
        refs = self.reference_points.to(device=x.device, dtype=x.dtype)
        distances = _pairwise_distance(x, refs, self.config.distance)
        top_k = min(int(self.config.top_k), int(refs.shape[0]))
        knn_dist, knn_idx = torch.topk(distances, k=top_k, largest=False, dim=-1)
        scaled = -knn_dist / max(float(self.config.temperature), 1e-8)
        weights = torch.softmax(scaled, dim=-1)
        support = (weights * knn_dist).sum(dim=-1)
        gathered_refs = refs[knn_idx]
        cosine_sim = F.cosine_similarity(
            F.normalize(x, dim=-1).unsqueeze(1),
            F.normalize(gathered_refs, dim=-1),
            dim=-1,
        )
        return {
            "vectors": x,
            "reference_points": refs,
            "distances": knn_dist,
            "knn_idx": knn_idx,
            "weights": weights,
            "support": support,
            "cosine_sim": cosine_sim,
        }

    def _select_init_indices(self, pool: torch.Tensor, choose_n: int) -> torch.Tensor:
        return _farthest_point_sampling(pool, choose_n, self.config.distance, self.seed)

    def _normalize_if_needed(self, refs: torch.Tensor) -> torch.Tensor:
        return F.normalize(refs, dim=-1)

    @staticmethod
    def _as_float(vectors: torch.Tensor, detach: bool) -> torch.Tensor:
        x = vectors.detach() if detach else vectors
        if x.ndim != 2:
            raise ValueError(f"Expected 2D token vectors, got {tuple(x.shape)}")
        return x.float()


def _pairwise_distance(x: torch.Tensor, refs: torch.Tensor, distance: str) -> torch.Tensor:
    x_norm = F.normalize(x, dim=-1)
    refs_norm = F.normalize(refs, dim=-1)
    return 1.0 - torch.matmul(x_norm, refs_norm.transpose(0, 1))


def _farthest_point_sampling(pool: torch.Tensor, choose_n: int, distance: str, seed: int) -> torch.Tensor:
    generator = torch.Generator(device=pool.device)
    generator.manual_seed(int(seed))
    first_idx = int(torch.randint(0, pool.shape[0], size=(1,), generator=generator, device=pool.device).item())
    chosen = [first_idx]
    min_dist = _pairwise_distance(pool, pool[first_idx : first_idx + 1], distance).squeeze(-1)
    for _ in range(1, choose_n):
        next_idx = int(torch.argmax(min_dist).item())
        chosen.append(next_idx)
        next_dist = _pairwise_distance(pool, pool[next_idx : next_idx + 1], distance).squeeze(-1)
        min_dist = torch.minimum(min_dist, next_dist)
    return torch.tensor(chosen, device=pool.device, dtype=torch.long)


def _compute_reference_targets(
    x: torch.Tensor,
    ref_points: torch.Tensor,
    knn_idx: torch.Tensor,
    weights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    num_refs = ref_points.shape[0]
    hidden_dim = x.shape[-1]
    repeated_x = x.unsqueeze(1).expand(-1, knn_idx.shape[1], -1).reshape(-1, hidden_dim)
    flat_idx = knn_idx.reshape(-1)
    flat_weights = weights.reshape(-1)
    numerators = torch.zeros(num_refs, hidden_dim, device=x.device, dtype=x.dtype)
    numerators.index_add_(0, flat_idx, repeated_x * flat_weights.unsqueeze(-1))
    denominators = torch.zeros(num_refs, device=x.device, dtype=x.dtype)
    denominators.index_add_(0, flat_idx, flat_weights)
    targets = ref_points.clone()
    mask = denominators > 0
    if mask.any():
        targets[mask] = numerators[mask] / denominators[mask].unsqueeze(-1)
    return targets, denominators


def compute_pull_loss(analysis: Dict[str, torch.Tensor]) -> torch.Tensor:
    return (analysis["weights"] * (1.0 - analysis["cosine_sim"])).sum(dim=-1).mean()


def compute_push_loss(analysis: Dict[str, torch.Tensor]) -> torch.Tensor:
    return (analysis["weights"] * (1.0 - analysis["cosine_sim"])).sum(dim=-1).mean()
