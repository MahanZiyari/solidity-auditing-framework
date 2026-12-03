"""
Top-level entrypoint module for Phase 3 MAF Audit Orchestrator.
Allows running via: python -m src.audit_orchestrator --contract ...
"""
import sys
from src.audit.maf_orchestrator import main

if __name__ == "__main__":
    sys.exit(main())
