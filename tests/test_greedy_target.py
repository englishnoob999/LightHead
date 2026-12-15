import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import patch


@unittest.skipUnless(find_spec("vllm") and find_spec("triton"), "requires vLLM and Triton")
class GreedyTargetTests(unittest.TestCase):
    def setUp(self):
        import torch

        if not torch.cuda.is_available():
            self.skipTest("requires CUDA")
        self.torch = torch

    def test_split_seed_intervals_use_original_row_and_local_column(self):
        from lighthead.core.metadata.kernels import seed_interval

        torch = self.torch
        device = "cuda"
        seeds = torch.tensor([[0, 1], [2, 3], [1, 3], [0, 2]], device=device, dtype=torch.int64)
        dense = torch.arange(1, 17, device=device, dtype=torch.float16).reshape(4, 4)
        values = torch.empty((4, 2), device=device)
        lower = torch.empty_like(values)
        upper = torch.empty_like(values)
        threshold = torch.empty(4, device=device)
        seed_mask = torch.zeros((4, 4), device=device, dtype=torch.bool)
        bad = torch.zeros(1, device=device, dtype=torch.int32)
        norms = torch.ones(4, device=device)
        for start in (0, 2):
            columns = seeds[start:start+2].reshape(-1)
            packed = dense.index_select(1, columns)
            seed_interval[(2,)](
                packed, seeds, norms, norms, values, lower, upper, threshold,
                seed_mask, bad, 4, 2, 4, 1, 0., 2, seeds, False, False, start,
                num_warps=4, enable_fp_fusion=False,
            )
        expected = dense.gather(1, seeds).float()
        torch.testing.assert_close(values, expected)
        self.assertTrue(bool(((lower <= expected) & (upper >= expected)).all()))
        self.assertEqual(int(bad.item()), 0)

    def test_pruned_bounds_keep_seed_cutoff_ties_and_flag_nonfinite(self):
        from lighthead.bounds.screening.kernels import initial_emit, validate_mask

        torch = self.torch
        device = "cuda"
        scores = torch.tensor([[-4., 4., 0., 2., -3., float("nan")]], device=device, dtype=torch.float16)
        norms = torch.zeros(6, device=device)
        residuals = torch.zeros((6, 1), device=device)
        activations = torch.ones((1, 1), device=device)
        seeds = torch.tensor([[True, False, False, False, False, False]], device=device)
        threshold = torch.zeros(1, device=device)

        results = []
        for prune in (False, True):
            bounds = [torch.full((1, 6), float("nan"), device=device) for _ in range(4)]
            ids = torch.empty((1, 6), device=device, dtype=torch.int32)
            counts = torch.zeros(1, device=device, dtype=torch.int32)
            bad = torch.zeros_like(counts)
            mask = torch.empty_like(seeds)
            initial_emit[(1, 1)](
                scores, norms, norms, residuals, activations, activations.flatten(),
                *bounds, seeds, threshold, ids, counts, bad, 6, 1, 1, 0., 8,
                False, False, mask, prune, num_warps=4, enable_fp_fusion=False,
            )
            # An excluded lane must stay excluded even if its storage contains
            # NaNs left over from a previous replay. Lane 5 must still flag.
            kept = torch.zeros_like(counts)
            validate_mask[(1, 1)](
                bounds[2], bounds[3], seeds, threshold, mask, kept, bad,
                6, 8, False, prune, num_warps=4,
            )
            results.append((mask.tolist(), kept.tolist(), bad.tolist()))
        self.assertEqual(results[0], results[1])
        self.assertEqual(results[0][0][0][:5], [True, True, True, True, False])
        self.assertEqual(results[0][2], [1])

    def test_candidate_argmax_uses_token_id_to_break_ties(self):
        from lighthead.native.lt_backend.serving_path import candidate_argmax

        torch = self.torch
        keys = torch.tensor([[42, 5, 71, 128], [128, 128, 128, 128]],
                            device="cuda", dtype=torch.int32)
        values = torch.tensor([[3, 3, 1, -float("inf")], [-float("inf")] * 4],
                              device="cuda", dtype=torch.float16)
        tokens = torch.empty((2, 3), device="cuda", dtype=torch.int64)
        bad = torch.zeros(1, device="cuda", dtype=torch.int32)
        candidate_argmax[(2,)](keys, values, None, tokens, bad, 128, 4, 4, False)
        self.assertEqual(tokens[0].tolist(), [5, 5, 5])
        self.assertEqual(bad.item(), 1)

    def test_row_fallback_keeps_certified_rows_across_union_overflow(self):
        from lighthead.native.lt_backend import row_fallback

        torch = self.torch
        x = torch.zeros((4, 8), device="cuda", dtype=torch.float16)
        winners = torch.tensor([1, 5, 7, 2], device="cuda")
        x[torch.arange(4, device="cuda"), winners] = 8
        weights = torch.eye(8, device="cuda", dtype=x.dtype)
        mask = torch.tensor([
            [1, 1, 1, 0, 0, 0, 0, 0],
            [0, 0, 0, 1, 1, 1, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 1],
            [1, 1, 1, 1, 1, 1, 1, 1],
        ], device="cuda", dtype=torch.bool)

        def gather(ids, count, cap, _bad):
            active = torch.arange(cap, device="cuda") < count
            selected = weights[torch.where(active, ids[:cap], 0).long()]
            return torch.where(active[:, None], selected, 0)

        path = SimpleNamespace(
            x=x, head=SimpleNamespace(w=weights, native_linear=torch.nn.functional.linear),
            m=4, n=8, capmax=4, active_caps=[4], policy="qualified", fp64=False,
            target_tokens=torch.full((4, 3), -1, device="cuda", dtype=torch.int64),
            force=torch.zeros((), device="cuda", dtype=torch.bool),
            enabled=torch.ones(1, device="cuda", dtype=torch.bool),
            route=torch.zeros((), device="cuda", dtype=torch.int32),
            used_capacity=torch.zeros(4, device="cuda", dtype=torch.int32), gather=gather,
        )
        state = dict(mask=mask, counts=mask.sum(dim=1, dtype=torch.int32),
                     bad=torch.tensor([0, 0, 1, 0], device="cuda", dtype=torch.int32))
        with patch.object(row_fallback, "stock_target_tokens", wraps=row_fallback.stock_target_tokens) as fallback:
            row_fallback.execute_rowwise_target(
                path, lambda condition, fn: fn() if condition.item() else None, state,
            )
            fallback.assert_called_once()
            self.assertEqual(fallback.call_args.args[-1].tolist(), [True, True, False, False])
        self.assertEqual(int(path.route), 2)
        torch.testing.assert_close(path.target_tokens, winners[:, None].expand(4, 3))

    def test_full_head_fallback_and_token_verification_match_vllm(self):
        from lighthead.integration.vllm.greedy_target import _verify_greedy, stock_target_tokens
        from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
        from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample

        torch = self.torch
        offsets = torch.tensor([0, 3, 6, 8, 9], device="cuda", dtype=torch.int32)
        lengths = offsets.diff()
        mapping = torch.arange(4, device="cuda", dtype=torch.int32)
        expanded = mapping.repeat_interleave(lengths)
        positions = torch.arange(9, device="cuda")
        local = (positions - offsets[:-1].repeat_interleave(lengths)).to(torch.int32)
        temperature = torch.zeros(4, device="cuda")
        seeds = torch.zeros(4, dtype=torch.int64, device="cuda")
        # All accepted, rejected after one, rejected placeholder even at the
        # lowest token ID, and a request with no draft tokens in the same batch.
        draft = torch.tensor([0, 7, 3, 0, 8, 20, 0, -1, 0], device="cuda")
        expected_winner = torch.tensor([7, 3, 9001, 8, 19, 9, 0, 4, 2], device="cuda")
        logits = torch.zeros((9, 9216), device="cuda", dtype=torch.float16)
        logits[positions, expected_winner] = 4
        logits[0, 9000] = 4
        logits[4, 1050] = 4

        tokens = torch.empty((9, 3), device="cuda", dtype=torch.int64)
        sampled = torch.empty((4, 3), device="cuda", dtype=torch.int64)
        counts = torch.empty(4, device="cuda", dtype=torch.int32)
        stock_target_tokens(logits, tokens, False)
        ordinary = gumbel_sample(
            logits, expanded, temperature, seeds, positions,
            apply_temperature=False, is_drafting=False,
        )
        torch.testing.assert_close(tokens[:, 2], ordinary)
        _verify_greedy[(4,)](tokens, draft, offsets, sampled, counts, 3, 4, num_warps=1)

        stock, stock_counts = rejection_sample(
            logits, None, draft, offsets, positions, mapping, expanded, local,
            temperature, seeds, 2,
        )
        torch.testing.assert_close(counts, stock_counts)
        self.assertEqual(counts.tolist(), [3, 2, 1, 1])
        used = torch.arange(3, device="cuda")[None, :] < counts[:, None]
        torch.testing.assert_close(sampled[used], stock[used])
        # The TP winner is an expanded view, with one score-independent ID per row.
        expanded_winners = expected_winner[:, None].expand(-1, 3)
        _verify_greedy[(4,)](
            expanded_winners, draft, offsets, sampled, counts, 3, 4,
            *expanded_winners.stride(), num_warps=1,
        )
        torch.testing.assert_close(counts, stock_counts)
        torch.testing.assert_close(sampled[used], stock[used])
