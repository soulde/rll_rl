Contribution
============

We welcome contributions from the community. Open an issue to discuss substantial changes, then submit a pull request
against ``develop``.

Code Style
----------
- Follow the `PEP 8 <https://peps.python.org/pep-0008/>`_ style guide for code.
- Follow the `Google Style Guide <https://sphinxcontrib-napoleon.readthedocs.io/en/latest/example_google.html>`_ for 
  docstrings.
- Use the `ruff <https://github.com/astral-sh/ruff>`_ linter and formatter to maintain code quality.


Workflow
--------
1. For new features, open an issue to discuss the proposed contribution.
2. Fork the repository and create a short-lived branch from ``develop``.
3. Implement the contribution and document user-visible changes.
4. Add yourself to the `CONTRIBUTORS.md <https://github.com/soulde/rll_rl/blob/main/CONTRIBUTORS.md>`_ file.
5. Run `pre-commit <https://pre-commit.com/>`_ to format and lint code with:

   .. code-block:: bash

      pre-commit run --all-files

6. Open a pull request to ``develop``.
