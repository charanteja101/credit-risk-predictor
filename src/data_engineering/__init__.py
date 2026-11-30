"""Stage 1, data engineering: ingest -> clean -> validate -> transform -> store.

Layers (medallion style):  bronze (raw, immutable)  ->  staging (cleaned)  ->  silver (validated + curated)
                           -> gold (model-ready features, written by stage 2)
"""
