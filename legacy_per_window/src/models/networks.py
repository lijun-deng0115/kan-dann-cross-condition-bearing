"""Feature extractor, GRL, classifiers, domain discriminator (Scheme A)."""

from __future__ import annotations

import torch
import torch.nn as nn

from .kan import KANLinear


class GradientReversalFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.alpha, None


def grl(x: torch.Tensor, alpha: float) -> torch.Tensor:
    return GradientReversalFn.apply(x, alpha)


def coral_loss(source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Deep CORAL: Frobenius norm between source/target feature covariances."""
    d = source.size(1)
    ns, nt = source.size(0), target.size(0)
    if ns < 2 or nt < 2:
        return source.new_zeros(())
    src_c = _covariance(source)
    tgt_c = _covariance(target)
    loss = (src_c - tgt_c).pow(2).sum() / (4.0 * d * d)
    return loss


def _covariance(x: torch.Tensor) -> torch.Tensor:
    n = x.size(0)
    xm = x - x.mean(dim=0, keepdim=True)
    return (xm.t() @ xm) / max(n - 1, 1)


class FeatureExtractor(nn.Module):
    """3-layer 1D-CNN -> 128-d GAP feature."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, 3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x).squeeze(-1)


class FCHead(nn.Module):
    def __init__(self, num_classes: int, feat_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feat_dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class FCHeadLN(nn.Module):
    """FC head with LayerNorm — isolates KAN vs normalization effect."""

    def __init__(self, num_classes: int, feat_dim: int = 128, hidden: int = 64, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class MatchedMLPHead(nn.Module):
    """Two-layer MLP head; hidden width chosen to match KAN-DANN parameter budget."""

    def __init__(
        self,
        num_classes: int,
        feat_dim: int = 128,
        hidden1: int = 88,
        hidden2: int = 64,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.hidden1 = hidden1
        self.hidden2 = hidden2
        self.net = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, hidden1),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden2, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class KANHead(nn.Module):
    def __init__(self, num_classes: int, feat_dim: int = 128, grid: int = 5, grid_head: int = 3, order: int = 3):
        super().__init__()
        self.norm = nn.LayerNorm(feat_dim)
        self.fc1 = KANLinear(feat_dim, 64, grid_size=grid, spline_order=order)
        self.fc2 = KANLinear(64, num_classes, grid_size=grid_head, spline_order=order)

    def forward(self, x):
        return self.fc2(self.fc1(self.norm(x)))


class DomainDiscriminator(nn.Module):
    def __init__(self, in_dim: int = 128, use_grl: bool = True):
        super().__init__()
        self.use_grl = use_grl
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
        if self.use_grl:
            x = grl(x, alpha)
        return self.net(x)


def _make_classifier(head: str, num_classes: int, feat_dim: int, kan_kw: dict, mlp_hidden: tuple[int, int]):
    if head == "kan":
        return KANHead(num_classes, feat_dim=feat_dim, **kan_kw)
    if head == "fc_ln":
        return FCHeadLN(num_classes, feat_dim=feat_dim)
    if head == "mlp_matched":
        h1, h2 = mlp_hidden
        return MatchedMLPHead(num_classes, feat_dim=feat_dim, hidden1=h1, hidden2=h2)
    return FCHead(num_classes, feat_dim=feat_dim)


class SourceOnly(nn.Module):
    def __init__(self, num_classes: int, head: str = "fc", feat_dim: int = 128, **kan_kw):
        super().__init__()
        self.feature = FeatureExtractor()
        mlp_hidden = kan_kw.pop("mlp_hidden", (256, 200))
        self.classifier = _make_classifier(head, num_classes, feat_dim, kan_kw, mlp_hidden)

    def forward(self, x, alpha: float = 0.0):
        feat = self.feature(x)
        logits = self.classifier(feat)
        return logits, None, feat


class DANN(nn.Module):
    def __init__(
        self,
        num_classes: int,
        head: str = "kan",
        use_grl: bool = True,
        feature: nn.Module | None = None,
        feat_dim: int = 128,
        disc_in_dim: int | None = None,
        **kan_kw,
    ):
        super().__init__()
        self.feature = feature if feature is not None else FeatureExtractor()
        mlp_hidden = kan_kw.pop("mlp_hidden", (256, 200))
        self.classifier = _make_classifier(head, num_classes, feat_dim, kan_kw, mlp_hidden)
        self.discriminator = DomainDiscriminator(in_dim=disc_in_dim or feat_dim, use_grl=use_grl)

    def forward(self, x, alpha: float = 1.0):
        feat = self.feature(x)
        logits = self.classifier(feat)
        domain = self.discriminator(feat, alpha)
        return logits, domain, feat


class CDANConcat(nn.Module):
    """Conditional DANN with concat(feat, softmax) — not standard multilinear CDAN."""

    def __init__(self, num_classes: int, feat_dim: int = 128, head: str = "fc", **kan_kw):
        super().__init__()
        self.num_classes = num_classes
        self.feat_dim = feat_dim
        self.feature = FeatureExtractor()
        mlp_hidden = kan_kw.pop("mlp_hidden", (256, 200))
        self.classifier = _make_classifier(head, num_classes, feat_dim, kan_kw, mlp_hidden)
        self.discriminator = nn.Sequential(
            nn.Linear(feat_dim + num_classes, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(64, 1),
        )

    def forward(self, x, alpha: float = 1.0):
        feat = self.feature(x)
        logits = self.classifier(feat)
        softmax = torch.softmax(logits, dim=1)
        disc_in = torch.cat([feat, softmax], dim=1)
        domain = self.discriminator(grl(disc_in, alpha))
        return logits, domain, feat


class CDANMultilinear(nn.Module):
    """Standard CDAN (Long et al.): multilinear map via outer product flatten.

    Softmax predictions are detached before the multilinear map so the domain
    discriminator cannot backprop into the classifier through the prediction
    branch — matching the original CDAN implementation.
    """

    def __init__(self, num_classes: int, feat_dim: int = 128, head: str = "fc", **kan_kw):
        super().__init__()
        self.num_classes = num_classes
        self.feat_dim = feat_dim
        self.feature = FeatureExtractor()
        mlp_hidden = kan_kw.pop("mlp_hidden", (256, 200))
        self.classifier = _make_classifier(head, num_classes, feat_dim, kan_kw, mlp_hidden)
        disc_in = feat_dim * num_classes
        self.discriminator = nn.Sequential(
            nn.Linear(disc_in, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(64, 1),
        )

    def forward(self, x, alpha: float = 1.0):
        feat = self.feature(x)
        logits = self.classifier(feat)
        # Detach predictions: domain loss affects features via outer product only.
        softmax = torch.softmax(logits, dim=1).detach()
        outer = torch.bmm(feat.unsqueeze(2), softmax.unsqueeze(1)).flatten(1)
        domain = self.discriminator(grl(outer, alpha))
        return logits, domain, feat


# Backward-compatible alias
CDAN = CDANConcat


class MCD(nn.Module):
    """Maximum Classifier Discrepancy: one extractor + two classifiers."""

    def __init__(self, num_classes: int, head: str = "fc"):
        super().__init__()
        self.feature = FeatureExtractor()
        make = (lambda: KANHead(num_classes)) if head == "kan" else (lambda: FCHead(num_classes))
        self.c1 = make()
        self.c2 = make()

    def forward(self, x, alpha: float = 0.0):
        feat = self.feature(x)
        y1, y2 = self.c1(feat), self.c2(feat)
        return y1, y2, feat
