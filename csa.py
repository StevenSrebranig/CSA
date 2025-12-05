"""
csa.py — Cognitive-Structural Analysis (CSA) v1.3
Lightweight Python implementation for coherence-layer mapping.

CSA models stability, disruption, and integration across five
interacting layers:
    - BCL: Baseline Coherence Layer
    - RSL: Regression-Sequence Layer
    - CLIL: Cross-Lifetime Integration Layer
    - DCL: Disruption Cascade Layer
    - HSEL: Hoffman-State Encroachment Layer

This module provides:
    - CSALayerMap: store and validate CSA layer data
    - coherence_score(): per-segment C(n)
    - coherence_gradient(): scalar + vector CG
    - fragmentation_index(): FI estimate
    - integration_coefficient(): IC estimate
    - segment_attractors(): per-segment attractor labels
    - attractor_pattern(): overall attractor classification
"""

from typing import Dict, List, Any, Optional, Tuple


class CSALayerMap:
    """
    CSALayerMap — lightweight implementation of CSA v1.3 core mechanics.

    Layers:
        BCL  — Baseline Coherence Layer
        RSL  — Regression-Sequence Layer
        CLIL — Cross-Lifetime Integration Layer
        DCL  — Disruption Cascade Layer
        HSEL — Hoffman-State Encroachment Layer

    Values may be ordinal (e.g., 0–3), numeric, or symbolic.
    Numeric/ordinal values are used for semi-formal calculations;
    symbolic values are carried but ignored in arithmetic.
    """

    LAYERS = ["BCL", "RSL", "CLIL", "DCL", "HSEL"]

    def __init__(
        self,
        layer_data: Dict[str, List[Any]],
        weights: Optional[Dict[str, float]] = None,
    ) -> None:
        """
        Args:
            layer_data: dict mapping each layer name to a list of values
                        (one value per narrative segment).
            weights: optional dict of per-layer weights used in C(n)
                     computation. If omitted, defaults to:
                        BCL=1, RSL=1, CLIL=1, DCL=1, HSEL=1
        """
        self._validate(layer_data)
        self.data = layer_data
        self.N = len(next(iter(layer_data.values())))
        self.weights = self._init_weights(weights)

    def _validate(self, layer_data: Dict[str, List[Any]]) -> None:
        for layer in self.LAYERS:
            if layer not in layer_data:
                raise ValueError(f"Missing layer: {layer}")
        lengths = {len(v) for v in layer_data.values()}
        if len(lengths) != 1:
            raise ValueError("All layer lists must have same length.")

    def _init_weights(self, weights: Optional[Dict[str, float]]) -> Dict[str, float]:
        default = {layer: 1.0 for layer in self.LAYERS}
        if weights is None:
            return default
        w = default.copy()
        for k, v in weights.items():
            if k in w:
                w[k] = float(v)
        return w

    # -----------------------------
    #  Helpers
    # -----------------------------
    @staticmethod
    def _num(val: Any) -> Optional[float]:
        """Return float(val) if possible, else None."""
        try:
            return float(val)
        except Exception:
            return None

    # -----------------------------
    #  Coherence score C(n) & CG
    # -----------------------------
    def coherence_score(self) -> List[Optional[float]]:
        """
        Compute C(n) for each segment using the conceptual formula:

            C(n) = (w_BCL * BCL
                    + w_RSL * RSL
                    + w_CLIL * CLIL)
                   - (w_DCL * DCL
                      + w_HSEL * HSEL)

        Only numeric/ordinal values are used; non-numerics are ignored
        for that term.
        """
        scores: List[Optional[float]] = []
        for i in range(self.N):
            pos = 0.0
            neg = 0.0

            for layer in ["BCL", "RSL", "CLIL"]:
                v = self._num(self.data[layer][i])
                if v is not None:
                    pos += self.weights[layer] * v

            for layer in ["DCL", "HSEL"]:
                v = self._num(self.data[layer][i])
                if v is not None:
                    neg += self.weights[layer] * v

            # If nothing was numeric at all, return None
            if pos == 0.0 and neg == 0.0:
                scores.append(None)
            else:
                scores.append(pos - neg)

        return scores

    def coherence_gradient(
        self,
    ) -> Tuple[List[Optional[float]], List[Dict[str, Optional[float]]]]:
        """
        Coherence Gradient (CG) between segments.

        Returns:
            cg_scalar: list of CG(n) = C(n+1) - C(n)
            cg_vector: list of dicts with per-layer delta:
                       v_next(layer) - v_now(layer)

        Note:
            Scalar CG follows the whitepaper: stabilizing layers (BCL, RSL, CLIL)
            contribute positively; destabilizing layers (DCL, HSEL) negatively.
            Vector CG is raw directional change per layer and is interpretive.
        """
        C = self.coherence_score()
        cg_scalar: List[Optional[float]] = []
        cg_vector: List[Dict[str, Optional[float]]] = []

        for i in range(self.N - 1):
            # Scalar CG
            if C[i] is not None and C[i + 1] is not None:
                cg_scalar.append(C[i + 1] - C[i])
            else:
                cg_scalar.append(None)

            # Vector CG (raw deltas)
            vec: Dict[str, Optional[float]] = {}
            for layer in self.LAYERS:
                v_now = self._num(self.data[layer][i])
                v_next = self._num(self.data[layer][i + 1])
                if v_now is not None and v_next is not None:
                    vec[layer] = v_next - v_now
                else:
                    vec[layer] = None
            cg_vector.append(vec)

        return cg_scalar, cg_vector

    # -----------------------------
    #  Fragmentation Index (FI)
    # -----------------------------
    def fragmentation_index(self) -> List[float]:
        """
        FI(n) = ||DCL(n)|| / (1 + ||CLIL(n)||)

        Using abs(value) as a simple 1D "norm".
        Non-numeric values are treated as 0.
        """
        fi: List[float] = []

        for i in range(self.N):
            dcl = self._num(self.data["DCL"][i]) or 0.0
            clil = self._num(self.data["CLIL"][i]) or 0.0
            dcl_mag = abs(dcl)
            clil_mag = abs(clil)
            fi.append(dcl_mag / (1.0 + clil_mag))

        return fi

    # -----------------------------
    #  Integration Coefficient (IC)
    # -----------------------------
    def integration_coefficient(self) -> List[Optional[float]]:
        """
        IC(n) = Strength(CLIL(n)) / Strength(DCL(n))

        Implemented as |CLIL| / |DCL| using numeric magnitudes.
        If DCL == 0 and CLIL > 0, returns inf.
        If both are 0, returns None.
        """
        ic: List[Optional[float]] = []

        for i in range(self.N):
            clil = self._num(self.data["CLIL"][i]) or 0.0
            dcl = self._num(self.data["DCL"][i]) or 0.0
            clil_mag = abs(clil)
            dcl_mag = abs(dcl)

            if dcl_mag == 0.0:
                if clil_mag > 0.0:
                    ic.append(float("inf"))
                else:
                    ic.append(None)
            else:
                ic.append(clil_mag / dcl_mag)

        return ic

    # -----------------------------
       #  Attractor Patterns
    # -----------------------------
    def segment_attractors(self) -> List[str]:
        """
        Classify each segment into a local attractor, using simple heuristics:

            - "Interface-Instability": HSEL dominates and is high.
            - "Disruption Cascade": DCL dominates over CLIL & BCL.
            - "Integrative": CLIL dominates.
            - "Stabilizing": BCL and RSL are relatively strong, DCL & HSEL low.
            - "Mixed": anything else.

        This approximates the whitepaper's attractor descriptions
        at a segment level.
        """
        labels: List[str] = []

        for i in range(self.N):
            vals = {layer: self._num(self.data[layer][i]) or 0.0 for layer in self.LAYERS}

            bcl = vals["BCL"]
            rsl = vals["RSL"]
            clil = vals["CLIL"]
            dcl = vals["DCL"]
            hsel = vals["HSEL"]

            max_layer = max(vals, key=vals.get)
            max_val = vals[max_layer]

            # Thresholds (tunable, but simple for now)
            high = max_val >= 2.0  # assuming 0–3 ordinal typical
            low_dcl_hsel = dcl <= 1.0 and hsel <= 1.0

            if max_layer == "HSEL" and high:
                labels.append("Interface-Instability")
            elif max_layer == "DCL" and high and dcl > clil and dcl > bcl:
                labels.append("Disruption Cascade")
            elif max_layer == "CLIL" and high:
                labels.append("Integrative")
            elif (bcl + rsl) >= (2.0 * max(dcl, hsel)) and low_dcl_hsel:
                labels.append("Stabilizing")
            else:
                labels.append("Mixed")

        return labels

    def attractor_pattern(self) -> str:
        """
        Provide an overall attractor summary based on segment labels.

        If a single label dominates, return that label.
        Otherwise, return "Mixed".
        """
        labels = self.segment_attractors()
        counts: Dict[str, int] = {}
        for lab in labels:
            counts[lab] = counts.get(lab, 0) + 1

        if not counts:
            return "Mixed"

        # Find majority label
        majority_label = max(counts, key=counts.get)
        total = sum(counts.values())
        if counts[majority_label] > total / 2.0:
            return majority_label
        return "Mixed"

    # -----------------------------
    #  Summary
    # -----------------------------
    def summary(self) -> Dict[str, Any]:
        """
        Convenience method returning all key diagnostics
        in a single dict.
        """
        cg_scalar, cg_vector = self.coherence_gradient()
        return {
            "coherence_score": self.coherence_score(),
            "coherence_gradient_scalar": cg_scalar,
            "coherence_gradient_vector": cg_vector,
            "fragmentation_index": self.fragmentation_index(),
            "integration_coefficient": self.integration_coefficient(),
            "segment_attractors": self.segment_attractors(),
            "overall_attractor_pattern": self.attractor_pattern(),
        }
