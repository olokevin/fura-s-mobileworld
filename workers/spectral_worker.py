"""vLLM WorkerExtension for EXP-P0-1: exact per-projection SVD spectral inheritance verification on GUI specialists.

Inherits fura_worker.WorkerExtension so pes_init / pes_update replay any FuRA-S ES history
bit-identically, then decomposes every individual decoder projection (q, k, v, o, gate, up, down) into:
  - full          : W' = U' diag(S') V'^T  (exact trained weight)
  - frames_only   : U' diag(S)  V'^T       (trained singular vectors + pretrained singular values)
  - spectrum_only : U  diag(S') V^T        (pretrained singular vectors + trained singular values)
  - base          : W  = U  diag(S)  V^T   (pretrained weight)

Also computes per-projection and per-layer ISO metrics (rho_Sigma, kappa, leading-16 principal angles).
"""
from __future__ import annotations

import math
from typing import Dict, List

import torch

import fura_worker as fw


def _proj_names_for(weight_name: str, n_segs: int) -> List[str]:
    if "qkv_proj" in weight_name and n_segs == 3:
        return ["q_proj", "k_proj", "v_proj"]
    if "gate_up_proj" in weight_name and n_segs == 2:
        return ["gate_proj", "up_proj"]
    if "o_proj" in weight_name:
        return ["o_proj"]
    if "down_proj" in weight_name:
        return ["down_proj"]
    return [f"seg{i}" for i in range(n_segs)]


def _principal_angle_max_deg(a: torch.Tensor, b: torch.Tensor, k: int = 16) -> float:
    ak = a[:, : min(k, a.shape[1])]
    bk = b[:, : min(k, b.shape[1])]
    sv = torch.linalg.svdvals(ak.t() @ bk).clamp(-1.0, 1.0)
    return float(torch.rad2deg(torch.arccos(sv.min())).item())


class WorkerExtension(fw.WorkerExtension):
    @torch.no_grad()
    def spectral_prepare(self) -> Dict:
        """Compute full SVD of W0 and W' for every individual decoder projection and cache 4 modes on CPU."""
        assert hasattr(self, "_pes") and self._pes, "Call pes_init + replay first"
        self._spec_cache: Dict[str, List[torch.Tensor]] = {
            "base": [],
            "full": [],
            "frames_only": [],
            "spectrum_only": [],
        }
        metrics: List[Dict] = []

        for w in self._pes:
            w0_full = w.w0.float()
            dw_full = w.phi(w.theta, None).float()
            wp_full = w0_full + dw_full

            base_buf = w.w0.detach().cpu().clone()
            full_buf = wp_full.to(w.p.dtype).detach().cpu().clone()
            frames_buf = torch.empty_like(wp_full, dtype=w.p.dtype)
            spec_buf = torch.empty_like(wp_full, dtype=w.p.dtype)

            pnames = _proj_names_for(w.name, len(w.segs))
            for (r0, r1, *_), pname in zip(w.segs, pnames):
                w0 = w0_full[r0:r1]
                wp = wp_full[r0:r1]
                dw = wp - w0
                m, n = w0.shape
                q = min(m, n)

                u, s, vh = torch.linalg.svd(w0, full_matrices=False)
                up, sp, vhp = torch.linalg.svd(wp, full_matrices=False)

                # Reconstructions
                w_frames = (up * s.unsqueeze(0)) @ vhp
                w_spec = (u * sp.unsqueeze(0)) @ vh
                frames_buf[r0:r1] = w_frames.to(w.p.dtype)
                spec_buf[r0:r1] = w_spec.to(w.p.dtype)

                # ISO spectral metrics
                dw_fro = float(dw.norm().item())
                w0_fro = float(w0.norm().item())
                if dw_fro > 1e-12:
                    rho_sigma = float((sp - s).norm().item() / dw_fro)
                    # diag(U^T dW V) = sum_row (U * (dW @ V))
                    diag_proj = (u * (dw @ vh.t())).sum(dim=0)
                    kappa = float((m * n / q) * (diag_proj.pow(2).sum().item() / (dw_fro ** 2)))
                    ang_u = _principal_angle_max_deg(u, up, 16)
                    ang_v = _principal_angle_max_deg(vh.t(), vhp.t(), 16)
                else:
                    rho_sigma, kappa, ang_u, ang_v = 0.0, 0.0, 0.0, 0.0

                # Extract layer index if present
                layer_idx = -1
                parts = w.name.split(".")
                if "layers" in parts:
                    li = parts.index("layers")
                    if li + 1 < len(parts) and parts[li + 1].isdigit():
                        layer_idx = int(parts[li + 1])

                metrics.append({
                    "weight": w.name,
                    "layer": layer_idx,
                    "proj": pname,
                    "shape": [m, n],
                    "rel_dw": dw_fro / max(w0_fro, 1e-12),
                    "rho_sigma": rho_sigma,
                    "kappa": kappa,
                    "angle_u_deg": ang_u,
                    "angle_v_deg": ang_v,
                })

            self._spec_cache["base"].append(base_buf)
            self._spec_cache["full"].append(full_buf)
            self._spec_cache["frames_only"].append(frames_buf.detach().cpu())
            self._spec_cache["spectrum_only"].append(spec_buf.detach().cpu())

        torch.cuda.empty_cache()

        def _med(xs):
            xs = sorted(xs)
            return xs[len(xs) // 2] if xs else 0.0

        summary = {
            "n_projections": len(metrics),
            "median_rel_dw": _med([x["rel_dw"] for x in metrics]),
            "median_rho_sigma": _med([x["rho_sigma"] for x in metrics]),
            "mean_rho_sigma": sum(x["rho_sigma"] for x in metrics) / max(1, len(metrics)),
            "median_kappa": _med([x["kappa"] for x in metrics]),
            "mean_kappa": sum(x["kappa"] for x in metrics) / max(1, len(metrics)),
            "median_angle_u_deg": _med([x["angle_u_deg"] for x in metrics]),
            "median_angle_v_deg": _med([x["angle_v_deg"] for x in metrics]),
        }
        return {"summary": summary, "per_projection": metrics}

    @torch.no_grad()
    def spectral_set_mode(self, mode: str) -> Dict:
        assert mode in self._spec_cache, f"Unknown mode {mode}"
        for w, buf in zip(self._pes, self._spec_cache[mode]):
            w.p.data.copy_(buf.to(w.p.device, dtype=w.p.dtype))
        torch.cuda.synchronize()
        return {"mode": mode, "n_weights": len(self._pes)}
