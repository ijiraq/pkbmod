# Container Execution & Verification Protocol
Before finishing any task that adds or modifies Python modules:
1. **Reference Existing Stack Patterns:** Before writing new code, inspect sibling modules in the current package (and `lsst.pipe.base` or `lsst.analysis.tools` if applicable) to match local conventions and existing vector/scalar actions.
2. **Design Output First:** State the planned class hierarchy (`Connections`, `Config`, `Task`/algorithm) and data types before editing files.
3. **Mandatory Verification Loop:** Run the following inside the active EUPS container shell:
   - `flake8 <modified_files>` (or `ruff check` if configured in the repo) to catch LSST line-length and docstring issues.
   - `pytest tests/test_<module>.py -v` to verify unit tests pass with zero `DeprecationWarning` regressions.
   - If any check fails, diagnose and fix it immediately before returning control.

