"""Clean Stage-2 TabM-mini ranker using the shared five-fold Stage-2 pipeline."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

_HERE = str(Path(__file__).resolve().parent)
if _HERE in sys.path:
    sys.path.remove(_HERE)
sys.path.insert(0, _HERE)
_DIAG21_PARENT = str(Path(__file__).resolve().parents[1])
if _DIAG21_PARENT not in sys.path:
    sys.path.append(_DIAG21_PARENT)

import numpy as np
import psutil
import torch
from torch import nn
from torch.nn import functional as F

import s21_titan_allsight as stage2


class TabMFeedSummaryContext(nn.Module):
    """O(N) permutation-equivariant feed summary context block between TabM layers.

    For each candidate i and TabM member m, computes strictly masked FP32 feed statistics:
      [h_i, h_i - mean(h), max(h) - h_i, (h_i - mean(h)) / std(h)]
    and adds a gated residual projection back into h_i.
    """

    def __init__(self, d_model: int, dropout: float = 0.18):
        super().__init__()
        self.d_model = int(d_model)
        self.norm = stage2.RMSNorm(4 * self.d_model)
        self.proj = nn.Sequential(
            nn.Linear(4 * self.d_model, self.d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(self.d_model, self.d_model),
        )
        nn.init.normal_(self.proj[3].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.proj[3].bias)
        self.gate = nn.Parameter(torch.tensor(0.25))

    def forward(self, h_valid: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = mask.shape
        n_members, dim = h_valid.shape[1], h_valid.shape[2]
        with torch.autocast(h_valid.device.type, enabled=False):
            hf = h_valid.new_zeros((bsz, seq_len, n_members, dim), dtype=torch.float32)
            hf[mask] = h_valid.float()
            mf = mask.float()[:, :, None, None]
            cnt = mf.sum(dim=1, keepdim=True).clamp_min(1.0)
            mean = (hf * mf).sum(dim=1, keepdim=True) / cnt
            diff = (hf - mean) * mf
            var = (diff * diff).sum(dim=1, keepdim=True) / cnt
            std = torch.sqrt(var + 1e-5)
            z_norm = (diff / std).clamp(-6.0, 6.0)
            h_max = hf.masked_fill(~mask[:, :, None, None], -1.0e9).amax(dim=1, keepdim=True)
            max_gap = (h_max - hf) * mf
            cat_valid = torch.cat((hf[mask], diff[mask], max_gap[mask], z_norm[mask]), dim=-1)
        delta = self.proj(self.norm(cat_valid.to(h_valid.dtype)))
        return h_valid + self.gate.to(h_valid.dtype) * delta


class TabMListwise(nn.Module):
    """Share the MLP across members while keeping input scales and heads independent."""

    n_loops = 1
    n_experts = 0

    def __init__(self, tab_dim, ple_edges, hidden_dim, cfg):
        super().__init__()
        self.members = cfg.members
        self.hidden_dim = hidden_dim
        self.use_feed_summary = bool(getattr(cfg, 'use_feed_summary', True))
        self.learnable_anchor_scale = bool(getattr(cfg, 'learnable_anchor_scale', True))
        self.anchor_scale_min = 0.40
        self.anchor_scale_max = 1.30
        self.ple = None
        if len(ple_edges):
            self.ple = stage2.PiecewiseLinearEmbedding(torch.from_numpy(ple_edges), 24, hidden_dropout=cfg.dropout)
        input_dim = tab_dim + hidden_dim + len(stage2.ROUTER_FEATURE_NAMES) + (24 if self.ple is not None else 0)
        self.input_scale = nn.Parameter(torch.empty(self.members, input_dim))
        nn.init.normal_(self.input_scale, mean=1.0, std=0.15)
        self.feature_dropout = nn.Dropout(cfg.feat_dropout)
        self.layer1 = nn.Sequential(nn.Linear(input_dim, cfg.d_model), nn.SiLU(), nn.Dropout(cfg.dropout))
        self.feed_summary = TabMFeedSummaryContext(cfg.d_model, dropout=cfg.dropout) if self.use_feed_summary else None
        self.layer2 = nn.Sequential(nn.Linear(cfg.d_model, cfg.d_model), nn.SiLU(), nn.Dropout(cfg.dropout))
        self.head_weight = nn.Parameter(torch.empty(self.members, cfg.d_model))
        self.head_bias = nn.Parameter(torch.zeros(self.members))
        nn.init.normal_(self.head_weight, std=0.01)
        if self.learnable_anchor_scale:
            self.anchor_scale = nn.Parameter(torch.tensor(0.85))
        else:
            self.register_parameter('anchor_scale', None)

    def effective_anchor_scale(self) -> torch.Tensor:
        if self.anchor_scale is None:
            return self.head_bias.new_tensor(1.0, dtype=torch.float32)
        return self.anchor_scale.float().clamp(self.anchor_scale_min, self.anchor_scale_max)

    def forward(self, batch):
        mask = batch['mask']
        x_parts = [batch['x'][mask].float(), batch['router_feats'][mask].float()]
        if self.hidden_dim:
            x_parts.append(batch['hidden'][mask].float())
        if self.ple is not None:
            ple_input = batch['x_ple'][mask].unsqueeze(0)
            valid = torch.ones(ple_input.shape[:2], dtype=torch.bool, device=mask.device)
            x_parts.append(self.ple(ple_input, valid).squeeze(0).float())

        x = self.feature_dropout(torch.cat(x_parts, dim=-1))
        if torch.is_autocast_enabled(x.device.type):
            x = x.to(torch.get_autocast_dtype(x.device.type))
        member_features = x[:, None, :] * self.input_scale.to(x.dtype)
        h = self.layer1(member_features)
        if self.feed_summary is not None:
            h = self.feed_summary(h, mask)
        features = self.layer2(h)
        residual = (features * self.head_weight.to(features.dtype)).sum(-1).float() + self.head_bias
        scores = batch['anchor'].new_zeros((*mask.shape, self.members), dtype=torch.float32)
        a_scale = self.effective_anchor_scale()
        scores[mask] = (a_scale * batch['anchor'][mask].float()).unsqueeze(-1) + residual

        # A mixture of member probabilities uses the same feed support as ListNet.
        log_prob = scores.masked_fill(~mask.unsqueeze(-1), -1.0e9).log_softmax(dim=1)
        combined = (torch.logsumexp(log_prob, dim=-1) - math.log(self.members)).masked_fill(~mask, 0.0)
        return {'loop_logits': [combined], 'member_logits': scores}


def listwise_loss(out, target, mask, _loop_weights, *, listnet_idcg_weight=False, feed_weight=None):
    """Average ListNet and weighted click-vs-negative LambdaNDCG over members and feeds."""
    scores = out['member_logits'].float().transpose(1, 2)
    clicked = (target > 0) & mask
    negatives = ~clicked & mask
    positives = clicked.sum(dim=-1)
    active = (positives > 0) & negatives.any(dim=-1)
    if not active.any():
        zero = scores.sum() * 0.0
        return zero, dict(total=0., listnet_kl=0., lambda_ndcg=0., pairwise_margin=0.)

    scores = scores[active]
    clicked, negatives, positives = clicked[active], negatives[active], positives[active]
    valid = clicked | negatives
    masked_scores = scores.masked_fill(~valid[:, None, :], -1.0e9)
    target_distribution = clicked[:, None, :] / positives[:, None, None]
    ce = -(target_distribution * masked_scores.log_softmax(dim=-1)).sum(-1)
    width = scores.shape[-1]
    discounts = torch.arange(width, device=scores.device, dtype=torch.float32).add(2).log2().reciprocal()
    discounts = discounts.masked_fill(torch.arange(width, device=scores.device) >= 300, 0.)
    idcg = discounts.cumsum(0)[positives.clamp(max=300) - 1]
    if listnet_idcg_weight:
        ce = ce * (positives / idcg)[:, None]

    order = masked_scores.detach().argsort(dim=-1, descending=True, stable=True)
    gain = torch.empty_like(scores).scatter_(-1, order, discounts.expand_as(scores))
    max_clicked = int(positives.max().item())
    indices = clicked.to(torch.int8).argsort(dim=-1, descending=True, stable=True)[:, :max_clicked]
    member_indices = indices[:, None, :].expand(-1, scores.shape[1], -1)
    pairs = clicked.gather(-1, indices)[:, None, :, None] & negatives[:, None, None, :]
    gap = scores.gather(-1, member_indices).unsqueeze(-1) - scores.unsqueeze(-2)
    swap = (gain.gather(-1, member_indices).unsqueeze(-1) - gain.unsqueeze(-2)).abs()
    weights = (swap / idcg[:, None, None, None]).masked_fill(~pairs, 0.)
    # Normalize each list by its NDCG pair mass so long lists do not dominate gradients.
    lam_per = (F.softplus(-gap) * weights).sum((-1, -2)) / weights.sum((-1, -2)).clamp_min(1.e-8)
    if feed_weight is not None:
        wf = feed_weight[active].float()[:, None]
        denom = (wf.sum() * ce.shape[1]).clamp_min(1.e-8)
        listnet = (ce * wf).sum() / denom
        lambdas = (lam_per * wf).sum() / denom
    else:
        listnet = ce.mean()
        lambdas = lam_per.mean()
    loss = 0.5 * (listnet + lambdas)
    full, kl, lam = torch.stack((loss, listnet, lambdas)).detach().tolist()
    return loss, dict(total=full, listnet_kl=kl, lambda_ndcg=lam, pairwise_margin=0.)


class TabMRecipe:
    label = 'S24'
    arm = 's24_tabm_listwise_stage2'
    report = 's24_tabm_report.json'
    source = Path(__file__)
    loss_description = '0.5*ListNet + 0.5*LambdaNDCG@300, averaged over members'
    make_model = TabMListwise
    loss = staticmethod(listwise_loss)

    @staticmethod
    def architecture(cfg):
        return {
            'type': 'TabM-mini-v3',
            'members': cfg.members,
            'width': cfg.d_model,
            'blocks': 2,
            'first_layer': 'member_input_scaling_then_shared_mlp',
            'feed_summary_context': bool(getattr(cfg, 'use_feed_summary', True)),
            'output': 'independent_member_heads',
            'ple_top_k': cfg.ple_top_k,
            'ple_bins': cfg.ple_bins,
            'feature_dropout': cfg.feat_dropout,
            'dropout': cfg.dropout,
            'inference': 'mean_member_probabilities',
            'anchor_residual': True,
            'learnable_anchor_scale': bool(getattr(cfg, 'learnable_anchor_scale', True)),
            'outer_refit_scale': float(getattr(cfg, 'outer_refit_scale', 1.10)),
        }


def build_arg_parser():
    parser = stage2.build_arg_parser()
    parser.description = __doc__
    parser.set_defaults(
        seeds='101,202',
        d_model=96,
        loops=1,
        experts=0,
        epochs=8,
        patience=3,
        dropout=0.18,
        batch_feeds=64,
        lr=0.0015,
        outer_refit_scale=1.10,
    )
    parser.add_argument('--members', type=int, default=16, help='independent TabM heads in one shared network')
    parser.add_argument(
        '--use-feed-summary',
        dest='use_feed_summary',
        action='store_true',
        default=True,
        help='Insert O(N) FeedSummaryContext [h, h-mean, max-h, (h-mean)/std] between TabM layers (default ON)',
    )
    parser.add_argument(
        '--no-feed-summary',
        dest='use_feed_summary',
        action='store_false',
        help='Disable FeedSummaryContext block',
    )
    return parser


def fixture_test(args, out):
    from eval_slot1_slot2_0412 import load_forecast

    stage2.configure_cpu_limits(args.threads)
    torch.manual_seed(412)
    device = torch.device('cpu')
    probe = TabMListwise(12, np.tile(np.array([0., .5, 1.], dtype=np.float32), (3, 1)), 4, args)
    mask = torch.arange(300)[None, :] < torch.tensor([5, 23, 300, 7])[:, None]
    target = torch.zeros_like(mask, dtype=torch.float32)
    target[:3, 2] = 1.
    target[1, 9] = 1.
    batch = dict(x=torch.randn(4, 300, 12), router_feats=torch.randn(4, 300, len(stage2.ROUTER_FEATURE_NAMES)),
                 hidden=torch.randn(4, 300, 4), x_ple=torch.randn(4, 300, 3), anchor=torch.randn(4, 300), mask=mask)
    result = probe(batch)
    loss, parts = listwise_loss(result, target, mask, (1.,))
    loss.backward()
    stage2.require(bool(torch.isfinite(loss)) and parts['lambda_ndcg'] > 0 and
                   all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in probe.parameters()),
                   'nonfinite TabM loss or gradients')
    probe.eval()
    with torch.inference_mode():
        reference = probe(batch)['loop_logits'][0]
        reversed_scores = probe({key: value.flip(1) for key, value in batch.items()})['loop_logits'][0].flip(1)
        stage2.require(torch.allclose(reference, reversed_scores, rtol=0., atol=2.e-6),
                       'TabM scores depend on candidate order')

    args.seeds = [101, 202]
    args.device = 'cpu'
    args.d_model = 32
    args.epochs = 2
    args.patience = 2
    args.stock_select_top = 12
    args.ple_top_k = 8
    args.ple_bins = 8
    args.batch_feeds = 16
    args.rich_competition = True
    args.latest_only = True
    layouts = None
    with TemporaryDirectory(prefix='s24-fixture-') as name:
        root = Path(name)
        # Verify the shared loader on each requested cardinality before using all five in the pipeline.
        data = stage2.make_fixture_dataset(root, hidden_count=5, hidden_dim_each=65)
        layouts = {s: cand.layout for s, cand in data[0].items()}
        if getattr(args, 'extra_panel_npzs', None):
            import stage2_mutant_utils as mutant_utils
            extras_new, receipts_new, col_names_new = mutant_utils.load_extra_panel_npzs(
                args.extra_panel_npzs,
                layouts,
                existing_extras=data[3],
                existing_col_names=data[4],
                existing_receipts=data[8],
                drop_cols=getattr(args, 'drop_extra_cols', None),
            )
            data = (*data[:3], extras_new, col_names_new, data[5], data[6], data[7], receipts_new, data[9])
        specs = [f'M{i}={root / f"m{i}_hidden.npz"}' for i in range(1, 6)]
        for count in (2, 3, 4, 5):
            hidden, receipts, _ = stage2.load_hidden_panels(specs[:count], layouts, fixture=True)
            stage2.require(len(receipts) == count and all(a.shape[1] == 65 * count for a in hidden.values()),
                           'hidden panel concatenation lost a channel')
        report = stage2.run_pipeline(*data[:-1], args, out, data[-1], device, fixture=True, scratch=root / 'scratch')

    forecast, seal = load_forecast(out, layouts, fixture=True)
    stage2.require(report['hidden_dim'] == 325 and len(report['folds']) == 5
                   and seal['val_usage'] == 'user_oof' and set(forecast) == {'val', 'test'}, 'fixture seal changed')
    mem = psutil.Process().memory_info()
    peak = max(mem.rss, getattr(mem, 'peak_wset', 0))
    if hasattr(psutil, 'RLIMIT_RSS') and hasattr(psutil.Process(), 'rlimit'):
        import resource

        peak = max(peak, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    stage2.require(peak <= 1.5 * (1 << 30), f'S24 fixture exceeded 1.5 GiB RSS ({peak} bytes)')
    record = dict(
        status='PASS',
        feeds=[5, 23, 300, 7],
        finite_forward_backward=True,
        candidate_order_equivariant=True,
        use_feed_summary=bool(getattr(args, 'use_feed_summary', True)),
        learnable_anchor_scale=bool(getattr(args, 'learnable_anchor_scale', True)),
        outer_refit_scale=float(getattr(args, 'outer_refit_scale', 1.10)),
        outer_refit_executed=all(f.get('outer_refit') is not None for f in report['folds']) if float(getattr(args, 'outer_refit_scale', 1.10)) > 0 else False,
        hidden_counts=[2, 3, 4, 5],
        hidden_dim=325,
        folds=5,
        forecast_loader='eval_slot1_slot2_0412.load_forecast',
        peak_rss_gib=peak / (1 << 30),
    )
    if args.donor_conf_feats:
        from stage2_donor_confidence import NAMES

        stage2.require(all(tuple(w.get('donor_confidence', ())) == NAMES for w in report['feature_widths'].values()),
                       'fixture did not train with the full donor confidence block')
        record['donor_confidence_columns'] = len(NAMES)
    stage2.json_out(out / 's24_self_test.json', record)
    print(json.dumps(record), flush=True)


def main():
    parser = build_arg_parser()
    args = parser.parse_args()
    if not 2 <= args.members <= 32 or args.loops != 1 or args.experts != 0:
        parser.error('S24 requires 2–32 members, one forward pass and no experts')
    args.recipe = TabMRecipe()
    if args.fixture or args.self_test:
        if args.out is None:
            with TemporaryDirectory(prefix='s24-proof-') as name:
                fixture_test(args, Path(name))
        else:
            fixture_test(args, args.out)
        return
    stage2.main(args)


if __name__ == '__main__':
    main()
