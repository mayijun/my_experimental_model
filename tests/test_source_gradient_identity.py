import unittest; import torch
from dev.probe_source_gradient_identity import _paired_stats, accumulate_vectors, averaged_vectors, difference_retention, direction_metrics, flatten_group_gradients, pair_metrics, parameter_groups
from dev.probe_crossmodal_source import apply_query_mask, donor_target_cells, fixed_eval_row
class SourceGradientVectorTests(unittest.TestCase):
    def test_crossmodal_query_masks_keep_special_and_pad_layout(self):
        ids = torch.tensor([[10, 20, 30, 0]])
        content = torch.tensor([[False, True, True, False]])
        targets = torch.tensor([[False, True, False, False]])
        content_masked = apply_query_mask(ids, content, 0, 99, 'content', targets)
        self.assertEqual(content_masked.tolist(), [[10, 99, 99, 0]])
        all_valid = apply_query_mask(ids, content, 0, 99, 'all_valid', targets)
        self.assertEqual(all_valid.tolist(), [[99, 99, 99, 0]])
        unchanged = apply_query_mask(ids, content, 0, 99, 'none')
        self.assertEqual(unchanged.tolist(), ids.tolist())
        with self.assertRaises(ValueError):
            apply_query_mask(ids, content, 0, 99, 'bad')

    def test_fixed_eval_rows_advance_one_per_requested_sample(self):
        self.assertEqual([fixed_eval_row(0, i) for i in range(3)], [0, 1, 2])
        self.assertEqual([fixed_eval_row(32, i) for i in range(3)], [32, 33, 34])


    def test_donor_cells_require_same_position_content_token(self):
        own = torch.tensor([[10, 20, 30, 40]])
        donor = torch.tensor([[11, 21, 0, 41]])
        donor_content = torch.tensor([[True, True, False, False]])
        targets = torch.tensor([[False, True, True, True]])
        pos, tokens, valid = donor_target_cells(own, donor, donor_content, targets)
        self.assertEqual(pos.tolist(), [[0, 1, 2, 3]])
        self.assertEqual(valid.tolist(), [[False, True, False, False]])
        self.assertEqual(tokens.tolist(), [[-1, 21, -1, -1]])

    def test_none_gradients_become_aligned_zero_coordinates(self):
        first = torch.nn.Parameter(torch.tensor([1.0, 2.0])); second = torch.nn.Parameter(torch.tensor([3.0])); rows = [('first', first), ('second', second)]
        pindex = {id(first): 0, id(second): 1}; grads = {'own': (torch.tensor([4.0, 5.0]), None), 'other': (None, torch.tensor([6.0])), 'zero': (None, None)}
        own = flatten_group_gradients(rows, grads, pindex, 'own'); other = flatten_group_gradients(rows, grads, pindex, 'other')
        zero = flatten_group_gradients(rows, grads, pindex, 'zero'); self.assertEqual(own.tolist(), [4.0, 5.0, 0.0])
        self.assertEqual(other.tolist(), [0.0, 0.0, 6.0]); self.assertEqual(zero.tolist(), [0.0, 0.0, 0.0]); self.assertEqual(own.shape, other.shape)
        self.assertEqual(own.shape, zero.shape)
    def test_empty_group_has_no_vector(self):
        self.assertIsNone(flatten_group_gradients([], {}, {}, 'own'))
    def test_pair_metrics_identical_opposite_and_zero(self):
        own = torch.tensor([1.0, 0.0]); other = own.clone(); zero = torch.zeros(2); same = pair_metrics(own, other, zero)
        self.assertAlmostEqual(same['swap_relative_to_mean_norm'], 0.0); self.assertAlmostEqual(same['own_other_cos'], 1.0)
        self.assertAlmostEqual(same['swap_over_general_source'], 0.0); opposite = pair_metrics(own, -own, zero)
        self.assertAlmostEqual(opposite['swap_relative_to_mean_norm'], 2.0); self.assertAlmostEqual(opposite['own_other_cos'], -1.0)
        self.assertAlmostEqual(opposite['swap_over_general_source'], 2.0); self.assertAlmostEqual(opposite['swap_energy_fraction_of_two'], 2.0)
        self.assertIsNone(opposite['swap_common_cos']); orthogonal = pair_metrics(torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0]), None)
        self.assertAlmostEqual(orthogonal['swap_common_cos'], 0.0, places=6); unavailable = pair_metrics(None, own, zero)
        self.assertFalse(unavailable['available'])
    def test_target_score_direction_signs(self):
        ce_own = torch.tensor([1.0, 0.0]); ce_other = torch.tensor([0.0, 1.0]); result = direction_metrics(ce_own, ce_other, -ce_own, -ce_other)
        self.assertTrue(result['available']); self.assertAlmostEqual(result['minus_ce_diff_direction_score_change'], 2.0)
        self.assertAlmostEqual(result['minus_ce_diff_score_cos'], 1.0, places=6); self.assertAlmostEqual(result['minus_own_ce_update_score_change'], 1.0)
        self.assertAlmostEqual(result['minus_other_ce_update_score_change'], -1.0)
        self.assertAlmostEqual(result['identity_minus_dce_dot_ds'], result['identity_normalizer_plus_score'], places=6)
        self.assertAlmostEqual(result['score_diff_squared_norm'], 2.0); self.assertFalse(direction_metrics(None, ce_other, -ce_own, -ce_other)['available'])
    def test_residual_group_excludes_only_specific_groups_not_all(self):
        model = torch.nn.Module(); model.txt_from_img = torch.nn.Linear(2, 2, bias=False); model.text_decoder = torch.nn.Linear(2, 2, bias=False)
        model.unlisted = torch.nn.Linear(2, 2, bias=False)
        for p in model.parameters():
            p.requires_grad_(True)
        groups = parameter_groups(model); self.assertEqual(len(groups['all_trainable']), 3)
        self.assertEqual([n for n, _ in groups['txt_from_img_reader']], ['txt_from_img.weight'])
        self.assertEqual([n for n, _ in groups['other_trainable']], ['unlisted.weight'])
    def test_window_average_matches_micro_loss_over_g(self):
        accum = {}; accumulate_vectors(accum, {'own': torch.tensor([2.0, 0.0]), 'other': torch.tensor([0.0, 2.0]), 'zero': None})
        accumulate_vectors(accum, {'own': torch.tensor([4.0, 2.0]), 'other': torch.tensor([2.0, 0.0]), 'zero': torch.tensor([1.0, 1.0])})
        averaged = averaged_vectors(accum, 2); self.assertEqual(averaged['own'].tolist(), [3.0, 1.0]); self.assertEqual(averaged['other'].tolist(), [1.0, 1.0])
        self.assertEqual(averaged['zero'].tolist(), [0.5, 0.5]); empty = averaged_vectors({}, 4); self.assertEqual(set(empty), {'own', 'other', 'zero'})
        self.assertTrue(all((v is None for v in empty.values())))
        with self.assertRaises(ValueError):
            averaged_vectors(accum, 0)
    def test_separate_autograd_average_equals_average_loss_gradient(self):
        x = torch.nn.Parameter(torch.tensor(0.3)); loss1 = (x - 1.0) ** 2; loss2 = (x - 3.0) ** 2; g1 = torch.autograd.grad(loss1, x, retain_graph=True)[0]
        g2 = torch.autograd.grad(loss2, x, retain_graph=True)[0]; accum = {}; accumulate_vectors(accum, {'own': g1}); accumulate_vectors(accum, {'own': g2})
        separate = averaged_vectors(accum, 2)['own']; combined = torch.autograd.grad((loss1 + loss2) / 2.0, x)[0]
        torch.testing.assert_close(separate, combined)
    def test_paired_stats_sign_counts_and_zero_bootstrap(self):
        rows = [
            {'own_mse': 1.0, 'other_mse': 1.5, 'zero_attention_mse': 1.2},
            {'own_mse': 2.0, 'other_mse': 1.8, 'zero_attention_mse': 2.0},
            {'own_mse': 1.0, 'other_mse': 1.0, 'zero_attention_mse': 0.9},
        ]
        stats = _paired_stats(rows, 'own_mse', 'other_mse', bootstrap_draws=0)
        self.assertEqual(stats['n'], 3)
        self.assertAlmostEqual(stats['mean_delta_other_minus_own'], 0.1)
        self.assertEqual(stats['worse_count'], 1)
        self.assertEqual(stats['improved_count'], 1)
        self.assertEqual(stats['unchanged_count'], 1)
        self.assertIsNone(stats['bootstrap_mean_ci95'])
        empty = _paired_stats([], 'own_mse', 'other_mse')
        self.assertEqual(empty, {'n': 0})
    def test_difference_retention_cancellation_and_alignment(self):
        own = torch.stack([torch.tensor([2.0, 0.0]), torch.tensor([1.0, 1.0])]); other = torch.stack([torch.tensor([0.0, 0.0]), torch.tensor([0.0, 0.0])])
        diffs = [2.0, 2.0 ** 0.5]; aligned = difference_retention(own.sum(0), other.sum(0), diffs); expected = float(own.sum(0).norm()) / sum(diffs)
        self.assertAlmostEqual(aligned, expected, places=6); cancelled = difference_retention(torch.zeros(2), torch.zeros(2), [1.0, 1.0])
        self.assertEqual(cancelled, 0.0); orthogonal = [torch.eye(4)[i] for i in range(4)]
        self.assertAlmostEqual(difference_retention(torch.stack(orthogonal).sum(0), torch.zeros(4), [1.0] * 4), 0.5, places=6)
        self.assertIsNone(difference_retention(None, own.sum(0), [1.0]))
if __name__ == '__main__':
    unittest.main()
