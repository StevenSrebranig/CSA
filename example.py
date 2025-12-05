from csa import CSALayerMap

# Circle-K example (Appendix C.1): S1–S3
layers = {
    "BCL":  [3, 1, 2],
    "RSL":  [3, 0, 2],
    "CLIL": [1, 3, 3],
    "DCL":  [0, 3, 1],
    "HSEL": [0, 3, 1],
}

m = CSALayerMap(layers)

print("Coherence scores C(n):")
print(m.coherence_score())
print()

cg_scalar, cg_vector = m.coherence_gradient()
print("Coherence Gradient (scalar):")
print(cg_scalar)
print("Coherence Gradient (vector):")
print(cg_vector)
print()

print("Fragmentation Index (FI):")
print(m.fragmentation_index())
print()

print("Integration Coefficient (IC):")
print(m.integration_coefficient())
print()

print("Segment attractors:")
print(m.segment_attractors())
print("Overall attractor pattern:")
print(m.attractor_pattern())
print()

print("Full summary():")
print(m.summary())
