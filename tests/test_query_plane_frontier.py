import runpy
from pathlib import Path

import torch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
frontier = runpy.run_path(str(SCRIPTS / "query_plane_frontier.py"))
merge = runpy.run_path(str(SCRIPTS / "query_plane_merge_scan.py"))


def test_phase_energy_recovers_axis_orthogonality_at_zero_phase():
    energies = torch.tensor([1.0, 0, 0, 4]).reshape(1, 2, 1, 2, 1)
    cross = torch.zeros(1, 2, 1, 1)
    score = frontier["phase_averaged_energy"]
    assert score(energies).item() == 2
    assert score(energies, cross, torch.tensor([1.0])).item() == 0
    assert score(energies, cross, torch.tensor([-1.0])).item() == 4


def test_exact_plane_allocations_count_only_saved_rows_after_rms():
    raw = torch.arange(1, 49, dtype=torch.float32).reshape(1, 2, 1, 2, 12)
    gains = torch.ones_like(raw)
    gains[..., 0] = 0
    mask, selected, full, reduced = frontier["allocate_planes"](raw, gains, 10, 1, True)
    assert int(mask.sum()) - 2 == 10
    assert int(selected.sum()) == 2
    assert (reduced <= full).all()
    assert mask[..., 0].all()


def test_adjacent_analytic_tail_matches_full_complex_svd():
    rng = torch.Generator().manual_seed(9148)
    q, k = [torch.randn(2, 3, 7, generator=rng, dtype=torch.complex128) for _ in range(2)]
    tail, total, _ = merge["adjacent_rank_one_tail"](q, k)
    explicit = q[..., None] * k.conj()[..., None, :]
    singular = torch.linalg.svdvals(explicit[:, :-1] + explicit[:, 1:]).square()
    torch.testing.assert_close(tail, singular[..., 1])
    torch.testing.assert_close(total, singular.sum(-1))
